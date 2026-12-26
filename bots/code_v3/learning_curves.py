"""
Learning curves of one training run in a single image, to see over- and underfitting.

train.py calls plot_learning_curves() after every epoch (checkpoint_dir/learning_curves.png),
so a run can be watched while it trains. Use this script directly to redraw a run, or to draw
one from a saved train.py printout.

The four panels:
    1. Loss                 train and val. Both falling = still learning. Val rising while train
                            keeps falling = overfitting (gray area, from the lowest val loss on).
    2. Accuracy             train and val, the best.pt epoch, and the single final test result.
    3. Gap                  train accuracy - val accuracy (balanced accuracy if recorded,
                            because train and val have different class mixes). Near 0 with low accuracy =
                            underfitting; growing = overfitting.
    4. Val accuracy by class   shows which class is missed (needs history.json).

"train (clean)" is measured after the epoch on a fixed sample of train clips without
augmentation or dropout, like val, so it can be compared with val. "train (augmented)" is the
running average during training; it is too low and hides part of the overfitting. Runs without
the clean score use the augmented one.

The verdict (see diagnose) is a rule of thumb, based on the loss only.

Usage:
    python learning_curves.py checkpoints/history.json
    python learning_curves.py results/rose/train_log.txt --out results/curves.png
    python learning_curves.py --self-test
"""

import argparse
import json
import re
import statistics
import tempfile
from pathlib import Path

import matplotlib  # type: ignore[import-not-found,import-untyped]
matplotlib.use("Agg")   # write files only, no window (works on servers without a display)
import matplotlib.pyplot as plt  # type: ignore[import-not-found,import-untyped]  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # type: ignore  # noqa: E402


MIN_EPOCHS = 5            # no verdict before this many epochs
LAST_EPOCHS = 3           # the end of a run = median of this many epochs (single ones are noisy)
MIN_LOSS_RISE = 0.02      # overfitting: val loss ends more than 2 % above its minimum

TRAIN_COLOR, VAL_COLOR, TEST_COLOR = "#257de0", "#f47230", "#00b894"
CLASS_COLORS = ("#6a4ce2", "#008a17", "#ee7fac", "#f2a600")
INK, INK_SECONDARY, SHADE = "#191919", "#666666", "#e9e9e9"

NUMBER = r"=([\d.]+)"
LOG_LINE = re.compile(rf"^epoch (\d+)/\d+ .*? train_loss{NUMBER}\s+train_acc{NUMBER}\s+"
                      rf"val_loss{NUMBER}\s+val_acc{NUMBER}"
                      rf"(?:.*? clean_train_loss{NUMBER}\s+clean_train_acc{NUMBER})?", re.M)
LOG_KEYS = ("epoch", "train_loss", "train_acc", "val_loss", "val_accuracy", "train_eval_loss",
            "train_eval_accuracy")


def read_run(path):
    """Read the per-epoch history from history.json or from a saved train.py printout.

    Args:
        path (str or Path): history.json, or a text file with train.py's "epoch ..." lines.

    Returns:
        list of dict: One entry per epoch, with the keys of train.train() (a printout only
            gives LOG_KEYS).

    Raises:
        ValueError: If the file holds no epochs.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        history = json.loads(text)
    else:
        history = [{key: int(value) if key == "epoch" else float(value)
                    for key, value in zip(LOG_KEYS, match.groups()) if value is not None}
                   for match in LOG_LINE.finditer(text)]
    if not history:
        raise ValueError(f"no epochs found in {path}")
    return history


def _clean_or_augmented(history):
    """Choose the train score to compare with val.

    Args:
        history (list of dict): Per-epoch entries.

    Returns:
        tuple: (loss key (str), accuracy key (str), is_clean (bool)).
    """
    if all("train_eval_loss" in h for h in history):
        return "train_eval_loss", "train_eval_accuracy", True
    return "train_loss", "train_acc", False


def best_entry(history):
    """The epoch best.pt was saved at.

    Args:
        history (list of dict): Per-epoch entries (see read_run).

    Returns:
        dict: The last entry marked saved_best; without marks (older runs, printouts) the first
            one with the highest val accuracy.
    """
    saved = [h for h in history if h.get("saved_best")]
    return saved[-1] if saved else max(history, key=lambda h: h["val_accuracy"])


def accuracy_gap(entry, acc_key):
    """Train - val accuracy of one epoch, in percentage points.

    Args:
        entry (dict): Per-epoch entry.
        acc_key (str): Train accuracy key, used if the balanced accuracies are not recorded.

    Returns:
        float: The gap; balanced accuracy on both sides if available.
    """
    if "train_eval_balanced_accuracy" in entry and "val_balanced_accuracy" in entry:
        return 100 * (entry["train_eval_balanced_accuracy"] - entry["val_balanced_accuracy"])
    return 100 * (entry[acc_key] - entry["val_accuracy"])


def diagnose(history):
    """Rule-of-thumb verdict on over- / underfitting, from the train and val loss.

    Overfitting: val loss ends more than MIN_LOSS_RISE above its minimum while train loss went
    on falling. Still learning (underfitting so far): the minimum is in the last LAST_EPOCHS
    epochs. Otherwise val loss has leveled off. "Ends" = median of the last LAST_EPOCHS epochs.

    Args:
        history (list of dict): Per-epoch entries (see read_run).

    Returns:
        dict: state ("too early", "overfitting", "still learning" or "leveled off"),
            lowest_loss_epoch (int), overfitting_from (int or None, first epoch after the
            lowest val loss) and text (str, the verdict in words).
    """
    loss_key, acc_key, is_clean = _clean_or_augmented(history)
    train = [h[loss_key] for h in history]
    val = [h["val_loss"] for h in history]
    lowest = val.index(min(val))
    lowest_epoch = history[lowest]["epoch"]
    val_rise = statistics.median(val[-LAST_EPOCHS:]) / val[lowest] - 1
    train_change = statistics.median(train[-LAST_EPOCHS:]) / train[lowest] - 1
    best = best_entry(history)
    gap = accuracy_gap(best, acc_key)

    start = None
    if len(history) < MIN_EPOCHS:
        state, text = "too early", f"Too early for a verdict (fewer than {MIN_EPOCHS} epochs)."
    elif lowest >= len(history) - LAST_EPOCHS:
        state = "still learning"
        text = (f"No overfitting so far: val loss was lowest at epoch {lowest_epoch}, near the "
                "end, so the model may still be underfitting and more epochs may help.")
    elif val_rise > MIN_LOSS_RISE and train_change < 0:
        state, start = "overfitting", history[lowest + 1]["epoch"]
        text = (f"Overfitting from about epoch {start}: val loss ends {val_rise:.0%} above its "
                f"minimum (epoch {lowest_epoch}) while train loss fell another "
                f"{-train_change:.0%}.")
    else:
        state = "leveled off"
        text = (f"No clear overfitting: val loss has leveled off since epoch {lowest_epoch}. If "
                f"train accuracy ({history[-1][acc_key]:.1%}) is also too low, the model is "
                "underfitting.")
    text += (f"\nAt best.pt (epoch {best['epoch']}) train accuracy is {gap:+.1f} points from val"
             + ("." if is_clean else " (train score with augmentation: the real gap is larger)."))
    return {"state": state, "lowest_loss_epoch": lowest_epoch, "overfitting_from": start,
            "text": text}


def class_accuracies(confusion):
    """Accuracy of each true class (its recall).

    Args:
        confusion (list of list of int): K x K counts, rows = true, columns = predicted.

    Returns:
        list of float: K values in [0, 1]; NaN for a class without clips.
    """
    return [row[i] / sum(row) if sum(row) > 0 else float("nan")
            for i, row in enumerate(confusion)]


def plot_learning_curves(history, path, classes=None, test=None, title=""):
    """Draw the four panels (see the module docstring) and save them as one PNG.

    Args:
        history (list of dict): Per-epoch entries (see read_run).
        path (str or Path): Output PNG (the folder is created if missing).
        classes (list of str, optional): Class names for panel 4. None = "class 0", ...
        test (dict, optional): Metrics of the final test (needs "epoch" and "accuracy"), as
            written by test.py. None = no test result yet.
        title (str): Name of the run, shown above the verdict.

    Returns:
        dict: Output of diagnose.
    """
    verdict = diagnose(history)
    loss_key, acc_key, is_clean = _clean_or_augmented(history)
    epochs = [h["epoch"] for h in history]
    best = best_entry(history)
    train_label = "train (clean)" if is_clean else "train (augmented)"

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    (ax_loss, ax_acc), (ax_gap, ax_class) = axes
    fig.suptitle(f"{title}\n{verdict['text']}".strip(), fontsize=12, color=INK, x=0.01, ha="left")

    def curve(ax, key, label, color, **style):
        ax.plot(epochs, [h[key] for h in history],
                **{"color": color, "label": label, "linewidth": 2, "marker": "o",
                   "markersize": 4, **style})

    # 1) loss
    curve(ax_loss, loss_key, train_label, TRAIN_COLOR)
    if is_clean:
        curve(ax_loss, "train_loss", "train (augmented)", TRAIN_COLOR, linewidth=1,
              linestyle=":", marker="")
    curve(ax_loss, "val_loss", "val", VAL_COLOR)
    ax_loss.axvline(verdict["lowest_loss_epoch"], color=INK_SECONDARY, linestyle="--",
                    linewidth=1, label=f"lowest val loss (epoch {verdict['lowest_loss_epoch']})")
    ax_loss.set_title("1. Loss (lower is better)")

    # 2) accuracy
    curve(ax_acc, acc_key, train_label, TRAIN_COLOR)
    if is_clean:
        curve(ax_acc, "train_acc", "train (augmented)", TRAIN_COLOR, linewidth=1,
              linestyle=":", marker="")
    curve(ax_acc, "val_accuracy", "val", VAL_COLOR)
    ax_acc.axvline(best["epoch"], color=INK_SECONDARY, linestyle="--", linewidth=1,
                   label=f"best.pt (epoch {best['epoch']}, val {best['val_accuracy']:.1%})")
    if test is not None:
        ax_acc.plot([test["epoch"]], [test["accuracy"]], linestyle="", marker="D", markersize=10,
                    color=TEST_COLOR, markeredgecolor="white", markeredgewidth=2, zorder=5,
                    label=f"final test ({test['accuracy']:.1%})")
    ax_acc.set_title("2. Accuracy (higher is better)")

    # 3) gap, in percentage points
    gaps = [accuracy_gap(h, acc_key) for h in history]
    ax_gap.axhline(0, color=INK_SECONDARY, linewidth=1)
    ax_gap.plot(epochs, gaps, color=INK, linewidth=2, marker="o", markersize=4)
    ax_gap.annotate(f"{gaps[-1]:+.1f}", (epochs[-1], gaps[-1]), textcoords="offset points",
                    xytext=(7, 0), va="center", color=INK)
    ax_gap.set_title(f"3. Gap: {train_label} - val accuracy")
    ax_gap.set_ylabel("percentage points")

    # 4) val accuracy of each class
    if all("val_confusion_matrix" in h for h in history):
        per_epoch = [class_accuracies(h["val_confusion_matrix"]) for h in history]
        for k in range(len(per_epoch[0])):
            name = classes[k] if classes else f"class {k}"
            ax_class.plot(epochs, [values[k] for values in per_epoch], linewidth=2, marker="o",
                          markersize=4, color=CLASS_COLORS[k % len(CLASS_COLORS)], label=name)
    else:
        ax_class.text(0.5, 0.5, "not recorded in this log\n(needs history.json)", ha="center",
                      va="center", transform=ax_class.transAxes, color=INK_SECONDARY)
    ax_class.set_title("4. Val accuracy by true class")

    for ax in axes.flat:
        if verdict["overfitting_from"] is not None:
            ax.axvspan(verdict["lowest_loss_epoch"], epochs[-1] + 0.5, color=SHADE, zorder=0,
                       label="overfitting" if ax is ax_loss else None)
        ax.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9, framealpha=0.9)
    for ax in (ax_acc, ax_class):
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return verdict


def _self_test():
    """Check the verdicts, reading a printout and drawing, on made-up histories.

    Returns:
        None
    """
    def make(train_losses, val_losses, **extra):
        return [{"epoch": i, "train_loss": t, "train_acc": 1 - t / 2, "val_loss": v,
                 "val_accuracy": 1 - v / 2, **extra}
                for i, (t, v) in enumerate(zip(train_losses, val_losses), 1)]

    # 1) verdicts
    falling = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]
    over = diagnose(make(falling, [0.7, 0.6, 0.55, 0.6, 0.62, 0.65, 0.7, 0.7]))
    assert (over["state"], over["lowest_loss_epoch"], over["overfitting_from"]) == (
        "overfitting", 3, 4), over
    learning = diagnose(make(falling, [x + 0.05 for x in falling]))
    assert learning["state"] == "still learning" and learning["overfitting_from"] is None, learning
    level = diagnose(make([0.7, 0.6] + [0.59] * 6, [0.7, 0.6] + [0.601] * 6))
    assert level["state"] == "leveled off", level
    assert diagnose(make(falling[:3], falling[:3]))["state"] == "too early", "verdict too early"
    print("[1] diagnose ... OK")

    # 2) the clean train score is preferred over the augmented one
    history = make([0.7] * 8, [0.7, 0.6, 0.55, 0.6, 0.62, 0.65, 0.7, 0.7])
    assert diagnose(history)["state"] != "overfitting", "augmented train loss is flat here"
    for h, loss in zip(history, falling):
        h.update(train_eval_loss=loss, train_eval_accuracy=1 - loss / 2,
                 val_confusion_matrix=[[3, 1], [2, 2]])
    assert diagnose(history)["state"] == "overfitting", "clean train loss was not used"
    print("[2] clean train score preferred ... OK")

    # 2b) best.pt epoch: the mark wins over the highest accuracy; the gap uses balanced accuracy
    assert best_entry(history)["epoch"] == 3, "without marks: highest val accuracy"
    marked = [dict(h, saved_best=h["epoch"] in (1, 5), train_eval_balanced_accuracy=0.9,
                   val_balanced_accuracy=0.7) for h in history]
    assert best_entry(marked)["epoch"] == 5, "the last saved_best mark should win"
    assert abs(accuracy_gap(marked[0], "train_acc") - 20) < 1e-9, "balanced gap expected"
    print("[2b] best_entry + accuracy_gap ... OK")

    # 3) accuracy by class
    assert class_accuracies([[3, 1], [2, 2]]) == [0.75, 0.5], class_accuracies([[3, 1], [2, 2]])
    print("[3] class_accuracies ... OK")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 4) a printout without and with the clean train score; other lines are ignored
        log = ("device: cpu\n"
               "epoch 1/2  lr=0.01000  train_loss=0.7793  train_acc=0.5725  val_loss=0.7712  "
               "val_acc=0.5411  val_f1=0.5788\n  new best val_acc=0.5411, saved best.pt\n"
               "epoch 2/2  lr=0.00500  train_loss=0.6000  train_acc=0.6074  val_loss=0.6479  "
               "val_acc=0.6777  val_f1=0.5522  clean_train_loss=0.5500  clean_train_acc=0.7000\n")
        (tmp / "log.txt").write_text(log, encoding="utf-8")
        first = {"epoch": 1, "train_loss": 0.7793, "train_acc": 0.5725, "val_loss": 0.7712,
                 "val_accuracy": 0.5411}
        second = {"epoch": 2, "train_loss": 0.6, "train_acc": 0.6074, "val_loss": 0.6479,
                  "val_accuracy": 0.6777, "train_eval_loss": 0.55, "train_eval_accuracy": 0.7}
        assert read_run(tmp / "log.txt") == [first, second], read_run(tmp / "log.txt")
        (tmp / "empty.txt").write_text("nothing here", encoding="utf-8")
        try:
            read_run(tmp / "empty.txt")
            raise RuntimeError("expected ValueError for a file with no epochs")
        except ValueError:
            pass
        print("[4] read_run ... OK")

        # 5) images: full history with test, one epoch only, and a log without class counts
        for name, run, test in (("full", history, {"epoch": 3, "accuracy": 0.7}),
                                ("one", history[:1], None), ("log", [first], None)):
            plot_learning_curves(run, tmp / "plots" / f"{name}.png", ["NonFight", "Fight"], test)
            assert (tmp / "plots" / f"{name}.png").stat().st_size > 10000, f"{name}.png is empty"
        print("[5] plot_learning_curves ... OK")

    print("All 5 checks passed.")


def main():
    """Parse the command line and draw the learning curves (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Learning curves: over- / underfitting")
    parser.add_argument("history", nargs="?",
                        help="history.json from train.py, or a saved train.py printout")
    parser.add_argument("--out", default=None,
                        help="output PNG (default: learning_curves.png next to `history`)")
    parser.add_argument("--test-metrics", default=None,
                        help="test result to show (default: test_metrics.json next to `history`, "
                             "if there is one)")
    parser.add_argument("--classes", nargs="+", default=["NonFight", "Fight"],
                        help="class names, as in the config (default: NonFight Fight)")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.history is None:
        parser.error("give a history.json or a train.py printout (or --self-test)")
    folder = Path(args.history).parent
    test_path = Path(args.test_metrics) if args.test_metrics else folder / "test_metrics.json"
    test = None
    if args.test_metrics or test_path.is_file():
        test = json.loads(test_path.read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else folder / "learning_curves.png"
    verdict = plot_learning_curves(read_run(args.history), out, args.classes, test,
                                   title=str(args.history))
    print(verdict["text"])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
