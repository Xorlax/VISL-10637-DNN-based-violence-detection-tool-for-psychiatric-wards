"""
Train TSMMobileNetV3 on the frames prepared by prepare_data.py.

Every epoch: one pass over train, then validation, then a fixed sample of train clips without
augmentation (the "clean" train score, comparable with val). Saves checkpoint_dir/last.pt
every epoch and checkpoint_dir/best.pt whenever the val score chosen by the config key
select_by improves (accuracy, or balanced_accuracy = mean of the accuracies of the classes).
After every epoch it also writes to checkpoint_dir:
    config.yaml               the config of this run
    history.json              all scores and latencies per epoch
    learning_curves.png       over- / underfitting at a glance (see learning_curves.py)
    accuracy_train.png, accuracy_val.png                   (see plot_history.py)

The test split (if splits_dir/test.csv exists) is scored only once, after the last epoch, with
best.pt: checkpoint_dir/test_metrics.json. Following the test accuracy during training would
tempt us to tune on it, which makes the test result optimistic.

The latency of every phase is printed and saved: train_latency, val_latency and
train_eval_latency (the clean train score) in history.json, test in test_metrics.json (see
utils.LatencyMeter).

With the config key ema, the model also keeps an exponential moving average (EMA) of its
weights, updated after every optimizer step:  ema = ema_decay * ema + (1 - ema_decay) * weights.
Val, the clean train score, best.pt / last.pt (key "model") and the final test then use the EMA
weights; the raw weights are saved too (key "raw_model") and their val score is logged as
val_raw_* in history.json, so the two can be compared. (EMA of weights: Polyak & Juditsky 1992;
used e.g. by EfficientNet and timm's ModelEmaV2.)

Training recipe (SGD with momentum, cosine learning-rate schedule, ImageNet init) follows
the official TSM training scripts:
    https://github.com/mit-han-lab/temporal-shift-module (main.py, --lr_type cos)
    Paper: Lin, Gan, Han, "TSM: Temporal Shift Module for Efficient Video Understanding",
           ICCV 2019 (arXiv:1811.08383)

Usage:
    python train.py [--config config.yaml] [--no-test] [--set seed=1 lr=0.005]
    python train.py --self-test
"""

import argparse
import json
import math
import random
import tempfile
from pathlib import Path

import torch  # type: ignore[import-not-found,import-untyped]
import yaml  # type: ignore[import-not-found,import-untyped]
from torch import nn  # type: ignore[import-not-found,import-untyped]
from torch.optim.swa_utils import (  # type: ignore[import-not-found,import-untyped]
    AveragedModel, get_ema_multi_avg_fn)
from torch.utils.data import DataLoader, Subset  # type: ignore[import-not-found,import-untyped]

from dataset import VideoDataset, check_split, draw_from_pool, read_split_csv
from learning_curves import plot_learning_curves
from plot_history import plot_history
from test import run_test
from utils import (OPTIONAL_DEFAULTS, LatencyMeter, build_model, compute_metrics, evaluate,
                   format_latency, get_device, load_checkpoint, load_config,
                   make_dummy_dataset, set_seed)


TRAIN_EVAL_CLIPS = 1000   # train clips scored without augmentation after every epoch


def make_loaders(cfg, device):
    """Build the train and val DataLoaders from the split CSVs.

    Args:
        cfg (dict): Config (splits_dir, frames_dir, n_segment, image_size, batch_size,
            num_workers).
        device (torch.device): Training device (pinned memory is used on a GPU).

    Returns:
        tuple:
            train_loader (DataLoader): Shuffled, augmented, drops the last partial batch.
            val_loader (DataLoader): Fixed order, no augmentation.
        Both yield (clips (B, T, 3, image_size, image_size) float, labels (B,) long).
    """
    splits_dir = Path(cfg["splits_dir"])
    loaders = []
    for split, is_train in (("train", True), ("val", False)):
        ds = VideoDataset(splits_dir / f"{split}.csv", cfg["frames_dir"], cfg["n_segment"],
                          cfg["image_size"], train=is_train,
                          strong_aug=cfg.get("strong_aug", OPTIONAL_DEFAULTS["strong_aug"]),
                          input_size=cfg.get("input_size"),
                          random_frames=cfg.get("random_frames", True))
        # drop_last in training: a batch of 1 clip breaks BatchNorm's batch statistics
        loaders.append(DataLoader(ds, batch_size=cfg["batch_size"], shuffle=is_train,
                                  num_workers=cfg["num_workers"],
                                  pin_memory=device.type == "cuda", drop_last=is_train))
    return tuple(loaders)


def make_train_eval_loader(cfg, device):
    """Build the DataLoader for the clean train score: a fixed sample of the train clips.

    It has its own random generators, so it doesn't change the random numbers of the training.

    Args:
        cfg (dict): Config (splits_dir, frames_dir, n_segment, image_size, batch_size,
            num_workers).
        device (torch.device): Training device (pinned memory is used on a GPU).

    Returns:
        DataLoader: TRAIN_EVAL_CLIPS clips (or all, if there are fewer), the same ones in
            every epoch, no augmentation; yields (clips (B, T, 3, H, W) float, labels (B,)).
    """
    ds = VideoDataset(Path(cfg["splits_dir"]) / "train.csv", cfg["frames_dir"],
                      cfg["n_segment"], cfg["image_size"], train=False,
                      input_size=cfg.get("input_size"))
    generator = torch.Generator().manual_seed(cfg["seed"])
    sample = torch.randperm(len(ds), generator=generator)[:TRAIN_EVAL_CLIPS].tolist()
    return DataLoader(Subset(ds, sample), batch_size=cfg["batch_size"], shuffle=False,
                      num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                      generator=generator)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, use_amp, latency=None,
                    ema=None):
    """Run one training pass over the loader.

    Args:
        model (nn.Module): Video classifier, (B, T, 3, H, W) -> logits (B, K).
        loader (DataLoader): Yields (clips (B, T, 3, H, W) float, labels (B,) long).
        optimizer (torch.optim.Optimizer): Optimizer over the model's parameters.
        criterion (nn.Module): Loss, e.g. nn.CrossEntropyLoss().
        device (torch.device): Device the model is on.
        scaler (torch.amp.GradScaler): Loss scaler for mixed precision (disabled = no-op).
        use_amp (bool): Run the forward pass under autocast (mixed precision).
        latency (LatencyMeter, optional): Gets the time per batch of the stages data (waiting
            for the DataLoader), transfer (copy to the device), forward (with the loss) and
            backward (with the optimizer step and the EMA update).
        ema (AveragedModel, optional): Moving average of the weights, updated after every
            optimizer step.

    Returns:
        tuple:
            mean_loss (float): Training loss averaged over all clips.
            accuracy (float): Training accuracy in [0, 1].
    """
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    latency = LatencyMeter(device) if latency is None else latency
    latency.start()
    for clips, labels in loader:
        latency.lap("data")
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        latency.lap("transfer")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(clips)                   # (B, K)
            loss = criterion(logits, labels)
        latency.lap("forward")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update_parameters(model)
        latency.lap("backward")

        total_loss += loss.item() * labels.shape[0]
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.shape[0]
        latency.stop(labels.shape[0])
    assert seen > 0, "the train loader gave no batches (fewer clips than batch_size?)"
    return total_loss / seen, correct / seen


def train(cfg, final_test=True):
    """Train the model for cfg["epochs"] epochs and save the checkpoints and graphs.

    Args:
        cfg (dict): The full config (see config.yaml).
        final_test (bool): Score best.pt on the test split after the last epoch (skipped if
            there is no test.csv). sweep.py turns it off, because only the run chosen by its
            val score should be tested. Default True.

    Returns:
        list of dict: One entry per epoch: epoch, lr, train_loss, train_acc, val_loss
            and the val metrics from utils.compute_metrics (val_accuracy, val_f1, ...), the
            same for the clean train score (train_eval_loss, train_eval_accuracy, ...), and
            train_latency, val_latency and train_eval_latency (LatencyMeter.summary), and
            saved_best (bool, best.pt was saved at this epoch). Also saved as
            checkpoint_dir/history.json.

    Raises:
        ValueError: If select_by is not "accuracy" or "balanced_accuracy", or the split breaks
            the rules (config key split_shares, see dataset.check_split).
    """
    select_by = cfg.get("select_by", OPTIONAL_DEFAULTS["select_by"])
    if select_by not in ("accuracy", "balanced_accuracy"):
        raise ValueError(f"select_by must be accuracy or balanced_accuracy, got {select_by!r}")
    if cfg.get("split_shares"):
        print(check_split(cfg["splits_dir"], cfg["split_shares"]))
    else:
        print(f"note: the split in {cfg['splits_dir']} is not checked (split_shares is not set)")
    set_seed(cfg["seed"])
    device = get_device()
    use_amp = cfg["amp"] and device.type == "cuda"   # autocast float16 only helps on a GPU
    print(f"device: {device}, mixed precision: {use_amp}")

    train_loader, val_loader = make_loaders(cfg, device)
    train_eval_loader = make_train_eval_loader(cfg, device)
    print(f"videos: train {len(train_loader.dataset)} ({len(train_eval_loader.dataset)} of them "
          f"for the clean train score), val {len(val_loader.dataset)}")

    # optional: new clips of one class in every epoch (own random generator, see draw_from_pool)
    pool = read_split_csv(cfg["nonfight_pool"]) if cfg.get("nonfight_pool") else None
    train_videos, pool_rng = train_loader.dataset.videos, random.Random(cfg["seed"])
    if pool:
        print(f"every epoch draws new clips from {cfg['nonfight_pool']} ({len(pool)} clips)")

    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    # EMA of the weights and of the BatchNorm statistics (use_buffers); starts as a copy
    ema = None
    if cfg.get("ema", OPTIONAL_DEFAULTS["ema"]):
        decay = cfg.get("ema_decay", OPTIONAL_DEFAULTS["ema_decay"])
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)
        print(f"EMA of the weights, decay {decay} (averages about the last "
              f"{1 / (1 - decay):.0f} steps; {len(train_loader)} steps per epoch)")
    scored = model if ema is None else ema.module   # the weights that are scored and saved

    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    best_score = -1.0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        if pool:   # the DataLoader workers start anew every epoch and get the new list
            train_loader.dataset.videos = draw_from_pool(train_videos, pool, pool_rng)
        meters = {phase: LatencyMeter(device) for phase in ("train", "val", "train_eval")}
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion,
                                                device, scaler, use_amp, meters["train"], ema)
        val_loss, preds, labels = evaluate(scored, val_loader, criterion, device, meters["val"])
        val_metrics = compute_metrics(preds, labels, num_classes=len(cfg["classes"]))
        entry = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
                 "val_loss": val_loss,
                 **{f"val_{key}": value for key, value in val_metrics.items()}}
        if ema is not None:   # the raw weights on val too, to see what the EMA changes
            raw_loss, preds, labels = evaluate(model, val_loader, criterion, device)
            raw_metrics = compute_metrics(preds, labels, num_classes=len(cfg["classes"]))
            entry.update({"val_raw_loss": raw_loss,
                          **{f"val_raw_{key}": value for key, value in raw_metrics.items()}})
        # clean train score: same conditions as val, so the two can be compared
        clean_loss, preds, labels = evaluate(scored, train_eval_loader, criterion, device,
                                             meters["train_eval"])
        clean_metrics = compute_metrics(preds, labels, num_classes=len(cfg["classes"]))
        entry.update({"train_eval_loss": clean_loss,
                      **{f"train_eval_{key}": value for key, value in clean_metrics.items()}})
        scheduler.step()

        print(f"epoch {epoch}/{cfg['epochs']}  lr={lr:.5f}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_metrics['accuracy']:.4f}  "
              f"val_f1={val_metrics['f1']:.4f}  clean_train_loss={clean_loss:.4f}  "
              f"clean_train_acc={clean_metrics['accuracy']:.4f}")
        by_class = "  ".join(f"{name}={acc:.4f}" for name, acc in
                             zip(cfg["classes"], val_metrics["class_accuracy"]))
        print(f"  val by class: {by_class}  balanced={val_metrics['balanced_accuracy']:.4f}  "
              f"(clean train balanced={clean_metrics['balanced_accuracy']:.4f})")
        if ema is not None:
            print(f"  EMA weights val_acc={val_metrics['accuracy']:.4f}, raw weights "
                  f"val_acc={entry['val_raw_accuracy']:.4f}")
        for phase, meter in meters.items():
            entry[f"{phase}_latency"] = meter.summary()
            print(f"  latency {phase:<10} {format_latency(entry[f'{phase}_latency'])}")
        entry["saved_best"] = val_metrics[select_by] > best_score
        history.append(entry)

        # save last.pt every epoch, best.pt when the val score improves
        state = {"epoch": epoch, "model": scored.state_dict(),
                 "optimizer": optimizer.state_dict(), "config": cfg, "val_metrics": val_metrics}
        if ema is not None:
            state["raw_model"] = model.state_dict()
        torch.save(state, ckpt_dir / "last.pt")
        if entry["saved_best"]:
            best_score = val_metrics[select_by]
            torch.save(state, ckpt_dir / "best.pt")
            print(f"  new best val {select_by}={best_score:.4f}, saved {ckpt_dir / 'best.pt'}")

        # history + graphs, rewritten every epoch so they can be watched live
        (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_history(history, ckpt_dir)
        verdict = plot_learning_curves(history, ckpt_dir / "learning_curves.png", cfg["classes"],
                                       title=str(ckpt_dir))

    # the test split, once, with the model chosen by its val score
    if final_test and (Path(cfg["splits_dir"]) / "test.csv").is_file():
        print("\nfinal test of best.pt:")
        test_metrics = run_test(dict(cfg, results_dir=str(ckpt_dir)), ckpt_dir / "best.pt", "test")
        plot_learning_curves(history, ckpt_dir / "learning_curves.png", cfg["classes"],
                             test_metrics, title=str(ckpt_dir))

    print(f"\n{verdict['text']}")
    print(f"done. best val {select_by}={best_score:.4f}; history.json and learning_curves.png in {ckpt_dir}")
    return history


def _self_test():
    """Check the training pieces end to end on a tiny fake dataset (CPU, a few seconds).

    Returns:
        None
    """
    set_seed(0)
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        frames_dir, splits_dir = make_dummy_dataset(tmp, videos_per_class=3, num_frames=8)
        # str paths: the config is stored in checkpoints, and torch.load(weights_only=True)
        # only accepts plain python types
        cfg = {"frames_dir": str(frames_dir), "splits_dir": str(splits_dir),
               "checkpoint_dir": str(Path(tmp) / "ckpt"), "classes": ["NonFight", "Fight"],
               "arch": "small", "n_segment": 4, "shift_div": 8, "causal_shift": False,
               "dropout": 0.5, "pretrained": False, "image_size": 64, "seed": 0,
               "batch_size": 2, "num_workers": 0, "epochs": 2, "lr": 0.01, "momentum": 0.9,
               "weight_decay": 0.0005, "amp": False}

        # 1) make_loaders: 6 train clips / batch 2 = 3 batches, 6 val clips, model input shape
        train_loader, val_loader = make_loaders(cfg, device)
        assert len(train_loader) == 3, f"expected 3 train batches, got {len(train_loader)}"
        assert len(val_loader.dataset) == 6, f"expected 6 val clips, got {len(val_loader.dataset)}"
        clips, labels = next(iter(train_loader))
        assert clips.shape == (2, 4, 3, 64, 64), f"bad batch shape {tuple(clips.shape)}"
        print("[1] make_loaders ... OK")

        # 2) train_one_epoch: finite loss, accuracy in [0, 1], weights change
        model = build_model(cfg)
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        loss, acc = train_one_epoch(model, train_loader, optimizer, nn.CrossEntropyLoss(),
                                    device, scaler, use_amp=False)
        assert math.isfinite(loss) and 0 <= acc <= 1, f"bad loss/acc: {loss}, {acc}"
        changed = sum(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
        assert changed > 0, "no parameter changed after a training epoch"
        print("[2] train_one_epoch ... OK")

        # 3) train: history per epoch, cosine lr goes down, last.pt / best.pt saved correctly
        history = train(cfg)
        assert [h["epoch"] for h in history] == [1, 2], f"bad history epochs {history}"
        assert history[1]["lr"] < history[0]["lr"], "cosine schedule should lower the lr"
        best_epoch = max(history, key=lambda h: h["val_accuracy"])["epoch"]   # first max
        last, best = (torch.load(Path(cfg["checkpoint_dir"]) / name, weights_only=True)
                      for name in ("last.pt", "best.pt"))
        assert last["epoch"] == 2, f"last.pt should be epoch 2, got {last['epoch']}"
        assert best["epoch"] == best_epoch, f"best.pt epoch {best['epoch']}, expected {best_epoch}"
        print("[3] train + checkpoints ... OK")

        # 3b) clean train score every epoch, test only once (with best.pt), graphs written
        assert all("train_eval_accuracy" in h for h in history), "clean train score missing"
        assert not any(key.startswith("test") for h in history for key in h), "test in history"
        ckpt_dir = Path(cfg["checkpoint_dir"])
        saved = json.loads((ckpt_dir / "history.json").read_text(encoding="utf-8"))
        assert saved == history, "history.json differs from the returned history"
        test_metrics = json.loads((ckpt_dir / "test_metrics.json").read_text(encoding="utf-8"))
        assert test_metrics["epoch"] == best_epoch, "the final test should use best.pt"
        for name in ("learning_curves", "accuracy_train", "accuracy_val"):
            assert (ckpt_dir / f"{name}.png").is_file(), f"{name}.png missing"
        for phase, stages in (("train", ["data", "transfer", "forward", "backward", "total"]),
                              ("val", ["data", "transfer", "model", "total"]),
                              ("train_eval", ["data", "transfer", "model", "total"])):
            for h in history:
                latency = h[f"{phase}_latency"]
                assert list(latency["stages"]) == stages, f"bad {phase} stages {latency}"
                assert latency["stages"]["total"]["mean_ms"] > 0, f"bad {phase} time {latency}"
        print("[3b] clean train score + final test + latency + graphs ... OK")

        # 3c) the clean train score uses the same clips every time and leaves the global random
        #     numbers (which the training uses) alone
        state = torch.get_rng_state()
        loader = make_train_eval_loader(cfg, device)
        first, second = (torch.cat([labels for _, labels in loader]) for _ in range(2))
        assert len(first) == 6 and torch.equal(first, second), f"{first} vs {second}"
        assert torch.equal(state, torch.get_rng_state()), "global random state was changed"
        print("[3c] make_train_eval_loader ... OK")

        # 3d) best.pt follows the score named by select_by; an unknown score is rejected
        for score in ("accuracy", "balanced_accuracy"):
            run_cfg = dict(cfg, select_by=score, checkpoint_dir=str(Path(tmp) / score))
            run = train(run_cfg, final_test=False)
            saved = torch.load(Path(tmp) / score / "best.pt", weights_only=True)
            expected = max(run, key=lambda h: h[f"val_{score}"])["epoch"]   # first max
            assert saved["epoch"] == expected == [h for h in run if h["saved_best"]][-1]["epoch"], (
                f"best.pt by {score}: epoch {saved['epoch']}, expected {expected}")
            assert not (Path(tmp) / score / "test_metrics.json").exists(), "test was not skipped"
        try:
            train(dict(cfg, select_by="test_accuracy"))
            raise RuntimeError("expected ValueError for an unknown select_by")
        except ValueError:
            pass
        print("[3d] select_by ... OK")

        # 3e) strong_aug and nonfight_pool change the training, and only the training
        rows = read_split_csv(Path(splits_dir) / "train.csv")
        (Path(tmp) / "pool.csv").write_text("video_id,label,num_frames\n" + "".join(
            f"{v},{label},{n}\n" for v, label, n in rows if label == 0), encoding="utf-8")
        for option in ({"strong_aug": True}, {"nonfight_pool": str(Path(tmp) / "pool.csv")}):
            run = train(dict(cfg, **option, checkpoint_dir=str(Path(tmp) / next(iter(option)))),
                        final_test=False)
            assert run[0]["train_loss"] != history[0]["train_loss"], f"{option} had no effect"
        print("[3e] strong_aug + nonfight_pool ... OK")

        # 3f) EMA: best.pt holds the EMA weights (they reproduce the val score), the raw ones
        #     are kept too and differ from them, and the raw val score is logged
        ema_dir = Path(tmp) / "ema"
        run = train(dict(cfg, ema=True, ema_decay=0.9, checkpoint_dir=str(ema_dir)),
                    final_test=False)
        assert all("val_raw_accuracy" in h for h in run), "raw val score missing"
        saved = torch.load(ema_dir / "best.pt", weights_only=True)
        assert any(not torch.equal(saved["model"][k], saved["raw_model"][k])
                   for k in saved["model"] if saved["model"][k].is_floating_point()), (
            "EMA weights equal the raw weights")
        model, ckpt = load_checkpoint(ema_dir / "best.pt", device)
        _, preds, labels = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
        assert compute_metrics(preds, labels, 2)["accuracy"] == ckpt["val_metrics"]["accuracy"]
        print("[3f] EMA of the weights ... OK")

        # 4) re-loading best.pt reproduces the val accuracy recorded during training
        model, ckpt = load_checkpoint(Path(cfg["checkpoint_dir"]) / "best.pt", device)
        _, preds, labels = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
        acc = compute_metrics(preds, labels, num_classes=2)["accuracy"]
        assert acc == ckpt["val_metrics"]["accuracy"], (
            f"reloaded val acc {acc} != saved {ckpt['val_metrics']['accuracy']}")
        print("[4] best.pt reproduces its val accuracy ... OK")

    print("All 4 checks passed.")


def main():
    """Parse the command line and train (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Train TSM-MobileNetV3")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML config")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="config values to change for this run")
    parser.add_argument("--no-test", action="store_true",
                        help="don't score best.pt on the test split at the end")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        cfg = load_config(args.config)
        if args.set:
            from sweep import parse_grid   # here, because sweep.py imports this file
            for key, values in parse_grid(args.set, cfg).items():
                if len(values) != 1:
                    parser.error(f"--set {key}: give one value (sweep.py tries several)")
                cfg[key] = values[0]
        train(cfg, final_test=not args.no_test)


if __name__ == "__main__":
    main()
