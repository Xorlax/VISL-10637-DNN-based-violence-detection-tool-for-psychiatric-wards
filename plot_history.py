"""
Plot accuracy as a function of the epoch: one graph each for the train, val and test sets.

train.py calls plot_history() after every epoch, so the graphs in checkpoint_dir are
always up to date while a run is in progress. Use this script directly to redraw them,
for example for a run that was trained before train.py wrote history.json.

Graphs written to out_dir:
    accuracy_train.png   accuracy of the training pass (augmented clips, dropout on,
                         weights still changing during the epoch), as printed by train.py
    accuracy_val.png     accuracy on the validation split after the epoch
    accuracy_test.png    accuracy on the test split after the epoch (only if recorded)
The three graphs share one y-axis range so they can be compared side by side. A dashed
line marks the best epoch, the one best.pt was saved at (best val score).

The test curve is for looking only. Choosing the epoch or the hyperparameters by test
accuracy would make the test result optimistic, so best.pt is still picked by val.

Usage:
    python plot_history.py checkpoints/history.json            (written by train.py)
    python plot_history.py results/train_log.txt               (a saved train.py printout)
    python plot_history.py <file> --out-dir some/folder        (default: next to <file>)
    python plot_history.py --self-test
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

import matplotlib  # type: ignore[import-not-found,import-untyped]
matplotlib.use("Agg")   # write files only, no window (works on servers without a display)
import matplotlib.pyplot as plt  # type: ignore[import-not-found,import-untyped]  # noqa: E402

from learning_curves import best_entry  # noqa: E402


# split name -> (history key, graph title, line color)
CURVES = {
    "train": ("train_acc", "Train accuracy (during training, with augmentation)", "tab:blue"),
    "val": ("val_accuracy", "Validation accuracy", "tab:orange"),
    "test": ("test_accuracy", "Test accuracy", "tab:green"),
}
LOG_LINE = re.compile(r"epoch (\d+)/\d+ .*?train_acc=([\d.]+).*?val_acc=([\d.]+)"
                      r"(?:.*?test_acc=([\d.]+))?")


def read_history(path):
    """Read a run's per-epoch history from history.json or from a saved train.py printout.

    Args:
        path (str or Path): history.json written by train.py / sweep.py, or a text file
            holding train.py's printed "epoch ..." lines.

    Returns:
        list of dict: One entry per epoch with "epoch", "train_acc", "val_accuracy" and,
            if it was recorded, "test_accuracy".

    Raises:
        ValueError: If the file holds no epochs.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        history = json.loads(text)
    else:
        history = []
        for match in LOG_LINE.finditer(text):
            entry = {"epoch": int(match[1]), "train_acc": float(match[2]),
                     "val_accuracy": float(match[3])}
            if match[4] is not None:
                entry["test_accuracy"] = float(match[4])
            history.append(entry)
    if not history:
        raise ValueError(f"no epochs found in {path}")
    return history


def plot_history(history, out_dir):
    """Draw one accuracy-vs-epoch graph per split and save them as PNG files.

    Args:
        history (list of dict): Per-epoch entries as returned by train.train() (needs
            "epoch", "train_acc", "val_accuracy"; "test_accuracy" is optional).
        out_dir (str or Path): Folder for the PNG files (created if missing).

    Returns:
        list of Path: The files written, in the order train, val, test.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    best_epoch = best_entry(history)["epoch"]   # = best.pt

    curves = {split: [h[key] for h in history]
              for split, (key, _, _) in CURVES.items() if all(key in h for h in history)}
    # one y range for all graphs, so they can be compared
    low = min(min(values) for values in curves.values())
    high = max(max(values) for values in curves.values())
    margin = max(0.02, 0.05 * (high - low))
    y_range = (max(0.0, low - margin), min(1.0, high + margin))

    written = []
    for split, values in curves.items():
        _, title, color = CURVES[split]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, values, marker="o", markersize=4, color=color, label=split)
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1,
                   label=f"best.pt (epoch {best_epoch}, best val)")
        at_best = values[epochs.index(best_epoch)]
        ax.annotate(f"{at_best:.3f}", (best_epoch, at_best), textcoords="offset points",
                    xytext=(6, -14), fontsize=9)
        peak = max(range(len(values)), key=values.__getitem__)
        ax.set_title(f"{title}\nmax {values[peak]:.3f} at epoch {epochs[peak]}, "
                     f"last {values[-1]:.3f}", fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_ylim(*y_range)
        ax.set_xlim(min(epochs) - 0.5, max(epochs) + 0.5)
        if len(epochs) <= 30:
            ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()
        path = out_dir / f"accuracy_{split}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    return written


def _self_test():
    """Check reading (JSON and printout) and plotting on a small made-up history.

    Returns:
        None
    """
    history = [{"epoch": e, "train_acc": 0.5 + 0.05 * e, "val_accuracy": 0.6 + 0.02 * (e % 3),
                "test_accuracy": 0.55 + 0.01 * e} for e in range(1, 6)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1) plot_history writes the three graphs
        written = plot_history(history, tmp / "plots")
        assert [p.name for p in written] == ["accuracy_train.png", "accuracy_val.png",
                                             "accuracy_test.png"], f"wrong files {written}"
        assert all(p.stat().st_size > 1000 for p in written), "a graph file is empty"
        print("[1] plot_history writes 3 graphs ... OK")

        # 2) history.json round trip
        (tmp / "history.json").write_text(json.dumps(history), encoding="utf-8")
        assert read_history(tmp / "history.json") == history, "history.json read wrongly"
        print("[2] read_history from JSON ... OK")

        # 3) a train.py printout, old format (no test) and new format (with test)
        log = ("device: cpu\n"
               "epoch 1/2  lr=0.01000  train_loss=0.7  train_acc=0.5725  val_loss=0.7  "
               "val_acc=0.5411  val_f1=0.5788\n  new best val_acc=0.5411, saved best.pt\n"
               "epoch 2/2  lr=0.00500  train_loss=0.6  train_acc=0.6074  val_loss=0.6  "
               "val_acc=0.6777  val_f1=0.5522  test_acc=0.6500  test_f1=0.6000\n")
        (tmp / "log.txt").write_text(log, encoding="utf-8")
        parsed = read_history(tmp / "log.txt")
        assert parsed == [{"epoch": 1, "train_acc": 0.5725, "val_accuracy": 0.5411},
                          {"epoch": 2, "train_acc": 0.6074, "val_accuracy": 0.6777,
                           "test_accuracy": 0.65}], f"printout parsed wrongly: {parsed}"
        print("[3] read_history from a printout ... OK")

        # 4) without test accuracy in every epoch, only train and val are drawn
        written = plot_history(parsed, tmp / "plots_no_test")
        assert [p.name for p in written] == ["accuracy_train.png", "accuracy_val.png"], (
            f"expected train + val only, got {written}")
        print("[4] missing test accuracy -> 2 graphs ... OK")

        # 5) a file with no epochs fails loudly
        (tmp / "empty.txt").write_text("nothing here", encoding="utf-8")
        try:
            read_history(tmp / "empty.txt")
            raise RuntimeError("expected ValueError for a file with no epochs")
        except ValueError:
            pass
        print("[5] empty file rejected ... OK")

    print("All 5 checks passed.")


def main():
    """Parse the command line and draw the graphs (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Plot accuracy per epoch (train/val/test)")
    parser.add_argument("history", nargs="?",
                        help="history.json from train.py, or a saved train.py printout")
    parser.add_argument("--out-dir", default=None,
                        help="folder for the graphs (default: the folder of `history`)")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.history is None:
        parser.error("give a history.json or a train.py printout (or --self-test)")
    out_dir = args.out_dir or Path(args.history).parent
    for path in plot_history(read_history(args.history), out_dir):
        print(f"saved {path}")


if __name__ == "__main__":
    main()
