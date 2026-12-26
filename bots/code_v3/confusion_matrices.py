"""
Confusion matrices for every trained model. Run it after train.py or sweep.py.

Finds every best.pt below the search folders (default: checkpoints/ and runs/) and evaluates
it with test.py's run_test(). All settings, including the data paths, come from the config
stored inside each checkpoint, so every model is scored on the dataset it was trained for.

  * train and val: every model. (train is scored without augmentation, so its accuracy
    differs from the train_acc printed during training.)
  * test: only the best model by VALIDATION accuracy, one per dataset (splits_dir), because
    choosing a model by its test score makes the test result optimistic. --test-all scores
    every model on test; don't use those numbers to choose a model.

Output, in --out-dir (default: results/confusion_matrices):
    <model folder>/<best or last>/<split>_confusion.png   counts + percent of each true class
    <model folder>/<best or last>/<split>_metrics.json    same content as test.py writes
    summary.csv                                           one row per model and split, with
                                                          the latency: clip_ms (data loading
                                                          + transfer + model) and
                                                          model_clip_ms (model only), per clip
                                                          in batches of the trained batch_size

Results newer than both the checkpoint and the split CSV are reused, so running it again
only evaluates new or retrained models (and results saved before latency was measured).

Usage:
    python confusion_matrices.py
    python confusion_matrices.py --search runs --include-last
    python confusion_matrices.py --test-all
    python confusion_matrices.py --self-test
"""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import torch  # type: ignore[import-not-found,import-untyped]
from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found,import-untyped]

from test import run_test
from utils import build_model, make_dummy_dataset, set_seed


SUMMARY_COLUMNS = ("model", "checkpoint", "epoch", "split", "clips", "accuracy", "precision",
                   "recall", "f1", "loss", "clip_ms", "model_clip_ms", "best_val", "image")
LATENCY_COLUMNS = ("clip_ms", "model_clip_ms")

# image layout (pixels) and colors: one blue ramp, light = 0 %, dark = 100 % of the true class
CELL, GAP, MARGIN, TITLE_HEIGHT = 220, 4, 32, 104
COLOR_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
BACKGROUND, INK, INK_SECONDARY = "#ffffff", "#191919", "#666666"


# ---------------------------------------------------------------------------
# Finding and evaluating the models
# ---------------------------------------------------------------------------
def find_checkpoints(search_dirs, include_last=False):
    """Find the checkpoints written by train.py below the search folders.

    Args:
        search_dirs (list of str or Path): Folders searched recursively; missing ones are
            skipped (runs/ only exists after a sweep).
        include_last (bool): Also return last.pt. Default False.

    Returns:
        list of tuple: (model name (str), checkpoint (Path)), sorted by path. The name is the
            checkpoint's folder starting at the search folder, e.g. "checkpoints/rose".

    Raises:
        FileNotFoundError: If no checkpoint is found.
        ValueError: If two different checkpoints would write to the same output folder.
    """
    filenames = ("best.pt", "last.pt") if include_last else ("best.pt",)
    found = {}
    for root in map(Path, search_dirs):
        for filename in filenames:
            for path in root.rglob(filename):
                name = (Path(root.resolve().name) / path.parent.relative_to(root)).as_posix()
                other = found.setdefault((name, path.stem), path)
                if other.resolve() != path.resolve():
                    raise ValueError(f"{other} and {path} have the same model name {name!r}; "
                                     "run them separately with different --out-dir")
    if not found:
        raise FileNotFoundError(f"no {' or '.join(filenames)} below "
                                f"{[str(d) for d in search_dirs]}")
    return [(name, path) for (name, _), path in sorted(found.items())]


def evaluate_split(checkpoint, train_cfg, split, out_dir):
    """Score one checkpoint on one split and draw its confusion matrix.

    Args:
        checkpoint (Path): Checkpoint written by train.py.
        train_cfg (dict): The config stored in that checkpoint.
        split (str): "train", "val" or "test".
        out_dir (Path): Folder for <split>_metrics.json and <split>_confusion.png.

    Returns:
        tuple:
            metrics (dict): Output of test.run_test (read from the JSON if it is up to date).
            image_path (Path): The saved image.
    """
    json_path = out_dir / f"{split}_metrics.json"
    image_path = out_dir / f"{split}_confusion.png"
    split_csv = Path(train_cfg["splits_dir"]) / f"{split}.csv"
    newest_input = max(checkpoint.stat().st_mtime_ns, split_csv.stat().st_mtime_ns)
    metrics = None
    if json_path.is_file() and json_path.stat().st_mtime_ns > newest_input:
        metrics = json.loads(json_path.read_text(encoding="utf-8"))
    if metrics is not None and "latency" in metrics:
        print(f"{split}: up to date, reusing {json_path}")
    else:
        metrics = run_test(dict(train_cfg, results_dir=str(out_dir)), checkpoint, split)
    draw_confusion_matrix(metrics, f"{out_dir.parent.name} ({out_dir.name}.pt)", image_path)
    return metrics, image_path


def confusion_matrices(search_dirs, out_dir, include_last=False, test_all=False):
    """Evaluate every trained model, draw the confusion matrices and write summary.csv.

    Args:
        search_dirs (list of str or Path): Folders searched for checkpoints.
        out_dir (str or Path): Output folder.
        include_last (bool): Also evaluate last.pt. Default False.
        test_all (bool): Score every model on test, not only the best by val. Default False.

    Returns:
        list of dict: Summary rows with the keys SUMMARY_COLUMNS.
    """
    out_dir = Path(out_dir)
    checkpoints = find_checkpoints(search_dirs, include_last)
    print(f"{len(checkpoints)} checkpoint(s) found")

    # train and val for every model
    models = []
    for i, (name, path) in enumerate(checkpoints, 1):
        print(f"\n[{i}/{len(checkpoints)}] {path}")
        train_cfg = torch.load(path, map_location="cpu", weights_only=True)["config"]
        model = {"name": name, "path": path, "cfg": train_cfg, "dir": out_dir / name / path.stem,
                 "best_val": False}
        model["results"] = {split: evaluate_split(path, train_cfg, split, model["dir"])
                            for split in ("train", "val")}
        models.append(model)

    # best model by val accuracy; models trained on different datasets are not comparable
    best = {}
    for model in models:
        dataset = str(Path(model["cfg"]["splits_dir"]).resolve())
        val_accuracy = model["results"]["val"][0]["accuracy"]
        if model["path"].name == "best.pt" and (
                dataset not in best or val_accuracy > best[dataset]["results"]["val"][0]["accuracy"]):
            best[dataset] = model
    for model in best.values():
        model["best_val"] = True

    # test for the chosen models
    for model in models:
        if model["best_val"] or test_all:
            print(f"\ntest set: {model['path']}" + ("  (best by val)" if model["best_val"] else ""))
            model["results"]["test"] = evaluate_split(model["path"], model["cfg"], "test",
                                                      model["dir"])
    if test_all and len(models) > len(best):
        print("\nNOTE: --test-all: choose the model by its val score, not by these test scores")

    rows = []
    for model in models:
        for split, (metrics, image_path) in model["results"].items():
            stages = metrics["latency"]["stages"]
            rows.append({"model": model["name"], "checkpoint": str(model["path"]), "split": split,
                         "clips": sum(map(sum, metrics["confusion_matrix"])),
                         "best_val": model["best_val"], "image": str(image_path),
                         "clip_ms": stages["total"]["per_clip_ms"],
                         "model_clip_ms": stages["model"]["per_clip_ms"],
                         **{key: metrics[key] for key in ("epoch", "accuracy", "precision",
                                                          "recall", "f1", "loss")}})
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {len(rows)} confusion matrices and {out_dir / 'summary.csv'}")
    return rows


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def row_percentages(confusion):
    """Share of each true class that got each prediction.

    Args:
        confusion (list of list of int): K x K counts, rows = true, columns = predicted.

    Returns:
        list of list of float: Same shape, each row sums to 100 (all 0 for an empty class).
    """
    return [[100 * n / sum(row) if sum(row) > 0 else 0.0 for n in row] for row in confusion]


def _fit_text(draw, text, size, max_width):
    """Shorten `text` in the middle until it fits, keeping both ends readable.

    Args:
        draw (ImageDraw.ImageDraw): Used to measure the text.
        text (str): Text to fit.
        size (int): Font size.
        max_width (int): Available width in pixels.

    Returns:
        str: The text, with "..." in the middle if it was too long.
    """
    font = ImageFont.load_default(size)
    short, keep = text, len(text)
    while draw.textlength(short, font=font) > max_width and keep > 2:
        keep -= 1
        short = text[:(keep + 1) // 2] + "..." + text[len(text) - keep // 2:]
    return short


def draw_confusion_matrix(metrics, title, path):
    """Save a confusion matrix as a PNG: count and percent of the true class in every cell.

    Args:
        metrics (dict): Output of test.run_test.
        title (str): First line of the image (the model).
        path (Path): Output PNG path.

    Returns:
        None
    """
    classes, confusion = metrics["classes"], metrics["confusion_matrix"]
    percentages = row_percentages(confusion)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label_width = int(max(measure.textlength(name, font=ImageFont.load_default(22))
                          for name in classes))
    left = MARGIN + max(label_width, 90) + 20        # row labels
    top = MARGIN + TITLE_HEIGHT + 72                 # title + column labels
    grid = len(classes) * CELL + (len(classes) - 1) * GAP
    width, height = left + grid + MARGIN, top + grid + MARGIN + 32
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def text(x, y, string, size, color=INK, anchor="la"):
        draw.text((x, y), string, font=ImageFont.load_default(size), fill=color, anchor=anchor)

    # title and scores
    text_width = width - 2 * MARGIN
    text(MARGIN, MARGIN, _fit_text(draw, title, 24, text_width), 24)
    text(MARGIN, MARGIN + 36, f"{metrics['split']} set, {sum(map(sum, confusion))} clips, "
                              f"epoch {metrics['epoch']}", 18, INK_SECONDARY)
    scores = (f"accuracy {metrics['accuracy']:.1%}    {classes[1]}: "
              f"precision {metrics['precision']:.1%}, recall {metrics['recall']:.1%}, "
              f"F1 {metrics['f1']:.1%}")
    text(MARGIN, MARGIN + 64, _fit_text(draw, scores, 18, text_width), 18, INK_SECONDARY)

    # axis titles
    text(left + grid / 2, top - 46, "Predicted", 18, INK_SECONDARY, "ms")
    text(left - 20, top - 14, "True", 18, INK_SECONDARY, "rs")

    # cells
    for i, name in enumerate(classes):
        offset = i * (CELL + GAP)
        text(left + offset + CELL / 2, top - 14, name, 22, anchor="ms")
        text(left - 20, top + offset + CELL / 2, name, 22, anchor="rm")
        for j, (count, percent) in enumerate(zip(confusion[i], percentages[i])):
            x, y = left + j * (CELL + GAP), top + offset
            step = round(percent / 100 * (len(COLOR_RAMP) - 1))
            color = "#ffffff" if step >= 4 else INK      # readable on dark / light blue
            draw.rounded_rectangle((x, y, x + CELL - 1, y + CELL - 1), 4, fill=COLOR_RAMP[step])
            text(x + CELL / 2, y + CELL / 2 - 16, f"{percent:.1f}%", 38, color, "mm")
            text(x + CELL / 2, y + CELL / 2 + 26, f"{count} clips", 20, color, "mm")
    text(left, top + grid + 16, "Percentages are of each true class (rows add up to 100%)", 15,
         INK_SECONDARY)
    image.save(path)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _self_test():
    """Check the search, model selection, outputs and reuse on tiny fake data and models.

    Returns:
        None
    """
    # 1) row percentages, including a class without clips
    assert row_percentages([[3, 1], [0, 0]]) == [[75.0, 25.0], [0.0, 0.0]], "bad percentages"
    print("[1] row_percentages ... OK")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        frames_dir, splits_dir = make_dummy_dataset(tmp, videos_per_class=3, num_frames=8)
        # val gets 2 NonFight + 3 Fight clips, so the two constant models below score 0.4 / 0.6
        val_lines = (splits_dir / "val.csv").read_text(encoding="utf-8").splitlines()
        (splits_dir / "val.csv").write_text("\n".join(val_lines[:1] + val_lines[2:]) + "\n",
                                            encoding="utf-8")
        cfg = {"classes": ["NonFight", "Fight"], "arch": "small", "n_segment": 4, "shift_div": 8,
               "causal_shift": False, "dropout": 0.5, "pretrained": False, "image_size": 64,
               "frames_dir": str(frames_dir), "splits_dir": str(splits_dir), "batch_size": 4,
               "num_workers": 0}
        set_seed(0)
        for name, always in (("a_nonfight", 0), ("b_fight", 1)):
            model = build_model(cfg)
            last_layer = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
            torch.nn.init.zeros_(last_layer.weight)
            with torch.no_grad():
                last_layer.bias.copy_(torch.tensor([1.0 - always, float(always)]))
            (tmp / "runs" / name).mkdir(parents=True)
            for filename in ("best.pt", "last.pt"):
                torch.save({"epoch": 1, "model": model.state_dict(), "config": cfg},
                           tmp / "runs" / name / filename)
        search, out = [tmp / "runs", tmp / "missing"], tmp / "out"

        # 2) find_checkpoints: names, last.pt only on request, nothing found = error
        names = [name for name, _ in find_checkpoints(search)]
        assert names == ["runs/a_nonfight", "runs/b_fight"], f"bad names {names}"
        assert len(find_checkpoints(search, include_last=True)) == 4, "last.pt not found"
        try:
            find_checkpoints([tmp / "missing"])
            raise RuntimeError("expected FileNotFoundError without checkpoints")
        except FileNotFoundError:
            pass
        print("[2] find_checkpoints ... OK")

        # 3) every model gets train + val; only the best by val gets test; matrices are right
        rows = confusion_matrices(search, out)
        done = [(r["model"], r["split"]) for r in rows]
        assert done == [("runs/a_nonfight", "train"), ("runs/a_nonfight", "val"),
                        ("runs/b_fight", "train"), ("runs/b_fight", "val"),
                        ("runs/b_fight", "test")], f"wrong model / split pairs: {done}"
        assert [r["best_val"] for r in rows] == [False, False, True, True, True], "wrong best"
        val = json.loads((out / "runs/b_fight/best/val_metrics.json").read_text(encoding="utf-8"))
        assert val["confusion_matrix"] == [[0, 2], [0, 3]], f"bad matrix {val}"
        print("[3] splits and best-by-val selection ... OK")

        # 4) images open, summary.csv matches the returned rows
        for row in rows:
            with Image.open(row["image"]) as image:
                image.verify()
        with open(out / "summary.csv", newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        assert saved == [{key: str(row[key]) for key in SUMMARY_COLUMNS} for row in rows], (
            "summary.csv differs from the returned rows")
        print("[4] images + summary.csv ... OK")

        # 5) second run reuses the results; a newer checkpoint, or a result without latency,
        #    is evaluated again
        def scores(rows):   # everything except the latency, which differs between runs
            return [{k: v for k, v in row.items() if k not in LATENCY_COLUMNS} for row in rows]

        assert all(row[key] > 0 for row in rows for key in LATENCY_COLUMNS), "latency missing"
        old_json = out / "runs/a_nonfight/best/train_metrics.json"
        old = json.loads(old_json.read_text(encoding="utf-8"))
        del old["latency"]
        old_json.write_text(json.dumps(old), encoding="utf-8")
        jsons = {name: out / f"runs/{name}/best/val_metrics.json"
                 for name in ("a_nonfight", "b_fight")}
        before = {name: path.stat().st_mtime_ns for name, path in jsons.items()}
        retrained = tmp / "runs" / "b_fight" / "best.pt"
        newer = before["b_fight"] + 1
        os.utime(retrained, ns=(newer, newer))
        assert scores(confusion_matrices(search, out)) == scores(rows), (
            "second run gave different results")
        assert "latency" in json.loads(old_json.read_text(encoding="utf-8")), (
            "a result without latency was reused")
        after = {name: path.stat().st_mtime_ns for name, path in jsons.items()}
        assert after["a_nonfight"] == before["a_nonfight"], "up-to-date model evaluated again"
        assert after["b_fight"] > before["b_fight"], "retrained model was not evaluated again"
        print("[5] reuse of finished results ... OK")

        # 6) --test-all and --include-last: 4 checkpoints x 3 splits
        rows = confusion_matrices(search, out, include_last=True, test_all=True)
        assert len(rows) == 12, f"expected 12 rows, got {len(rows)}"
        assert {r["checkpoint"] for r in rows if r["best_val"]} == {str(retrained)}, "wrong best"
        print("[6] --test-all / --include-last ... OK")

    print("All 6 checks passed.")


def main():
    """Parse the command line and create the confusion matrices (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Confusion matrices for every trained model")
    parser.add_argument("--search", nargs="+", default=["checkpoints", "runs"],
                        help="folders searched for best.pt (default: checkpoints runs)")
    parser.add_argument("--out-dir", default="results/confusion_matrices", help="output folder")
    parser.add_argument("--include-last", action="store_true", help="also evaluate last.pt")
    parser.add_argument("--test-all", action="store_true",
                        help="score every model on test, not only the best by val accuracy")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        confusion_matrices(args.search, args.out_dir, args.include_last, args.test_all)


if __name__ == "__main__":
    main()
