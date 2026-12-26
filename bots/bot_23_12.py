"""
bot_23_12: a grid of training runs on the 75-frame 60/20/20 split (planned 23.12.2026).

Every run is config_rose.yaml (as frozen in bots/bot_23_12/code) with these values changed:
    weight_decay  0.0005, 0.001, 0.002, 0.005
    lr            0.005, 0.01, 0.015, 0.02
    seed          0, 1, 2
    dropout       0.5, 0.6
    batch_size    16, 20
= 4 x 4 x 3 x 2 x 2 = 192 runs. Fixed for all of them (config_rose.yaml of 23.12.2026): 75
frames per clip, n_segment 25, whole frame letterboxed to 256x455, flip + random frame per
segment as the only augmentations, EMA of the weights, causal shift, 25 epochs; best.pt by val
balanced accuracy; the test split is never used (bot.py runs train.py --no-test).

The runs are done in this order, so that the most useful results come first:
    1. dropout 0.5, batch 16, seed 0       the 16 lr x weight_decay pairs
    2. dropout 0.5, batch 16, seeds 1, 2   the same pairs again
    3. dropout 0.6, batch 16, seeds 0-2
    4. batch 20 (all of the above again). Batch 20 is expected NOT to fit into the 24 GB of the
       GPU (measured: ~1.2 GiB per clip at 25 frames, 256x455, so ~24 GiB); such a run fails
       in its first minute, bot.py logs it and goes on.
The runs are dealt out in turn to --gpus queues (one Slurm job = one GPU each), so all GPUs work
through the same order.

How it works: bot.py (frozen copy in bots/bot_23_12/code) works through each queue; the queues
(bots/bot_23_12/*.queue) are read again before every run, so lines can be deleted to shorten the
grid while it runs. The cluster allows at most 5 days per job, so every queue gets a chain of
CHAIN jobs of 5 days, each one starting when the one before ended; a run that was cut off at
the end of a job starts again in the next one. Results: runs/bot_23_12/<queue>/<run>/ (history.json, best.pt, graphs, ...)
and runs/bot_23_12/summary.csv. A restarted job skips the finished runs.

Usage (on the login machine, from the project folder):
    python bots/bot_23_12.py setup [--gpus 2]   freeze the code, write the queues (once)
    python bots/bot_23_12.py start              submit a chain of Slurm jobs per queue
    python bots/bot_23_12.py status             progress and the best runs so far
"""

import argparse
import csv
import itertools
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT = Path("/ugproj/visl-prj10637")
HERE = PROJECT / "bots" / "bot_23_12"       # queues + frozen code
CODE = HERE / "code"
OUT = PROJECT / "runs" / "bot_23_12"
JOB = PROJECT / "bots" / "bot_23_12_job.sh"
CODE_FILES = ("benchmark.py", "bot.py", "confusion_matrices.py", "dataset.py", "infer.py",
              "learning_curves.py", "plot_history.py", "prepare_data.py", "sweep.py", "test.py",
              "train.py", "tsm_mobilenetv3.py", "utils.py", "config_rose.yaml")

WEIGHT_DECAYS = (0.0005, 0.001, 0.002, 0.005)
LRS = (0.005, 0.01, 0.015, 0.02)
SEEDS = (0, 1, 2)
DROPOUTS = (0.5, 0.6)
BATCH_SIZES = (16, 20)

CHAIN = 5          # jobs per queue, one after the other: the QoS allows at most 5 days per job
SBATCH = ["sbatch", "-p", "part-ugproj", "--qos=qos-ugproj", "-A", "acct-ugproj",
          "-w", "ece-ugproj1", "--gres=gpu:1", "-c", "10", "--mem=40G", "--time=5-00:00:00",
          "--requeue", "--open-mode=append"]


def grid():
    """All runs, in the order they should be done (see the module docstring).

    Returns:
        list of dict: name (str) and changes (dict of config key -> value).
    """
    blocks = [(0.5, 16, (0,)), (0.5, 16, (1, 2)), (0.6, 16, SEEDS)]
    blocks += [(dropout, 20, seeds) for dropout, _, seeds in blocks]
    runs = []
    for dropout, batch, seeds in blocks:
        for seed, wd, lr in itertools.product(seeds, WEIGHT_DECAYS, LRS):
            changes = {"lr": lr, "weight_decay": wd, "dropout": dropout,
                       "batch_size": batch, "seed": seed}
            name = f"{len(runs) + 1:03d}_lr{lr}_wd{wd}_do{dropout}_bs{batch}_s{seed}"
            runs.append({"name": name, "changes": changes})
    assert len(runs) == (len(WEIGHT_DECAYS) * len(LRS) * len(SEEDS) * len(DROPOUTS)
                         * len(BATCH_SIZES)), "the grid has the wrong size"
    return runs


def setup(gpus):
    """Freeze the code and write one queue file per GPU (refuses to do it twice).

    Args:
        gpus (int): Number of queues (parallel Slurm jobs).

    Returns:
        None
    """
    if HERE.exists():
        sys.exit(f"{HERE} exists already; delete it first to set up again")
    CODE.mkdir(parents=True)
    for name in CODE_FILES:
        shutil.copy2(PROJECT / name, CODE / name)
    runs = grid()
    for g in range(gpus):
        lines = ["# bot_23_12, written by bots/bot_23_12.py; delete lines to skip runs",
                 "# run name | code folder | changes to config_rose.yaml"]
        lines += [f"{run['name']} | code | " +
                  " ".join(f"{k}={v}" for k, v in run["changes"].items())
                  for run in runs[g::gpus]]
        (HERE / f"bot_23_12_gpu{g + 1}.queue").write_text("\n".join(lines) + "\n",
                                                          encoding="utf-8")
    print(f"code frozen in {CODE}; {len(runs)} runs in {gpus} queues in {HERE}")


def start():
    """Submit a chain of CHAIN Slurm jobs per queue that isn't in Slurm already.

    Returns:
        None
    """
    queues = sorted(HERE.glob("*.queue"))
    if not queues:
        sys.exit("no queues: run 'setup' first")
    (PROJECT / "bots" / "logs").mkdir(exist_ok=True)
    running = subprocess.run(["squeue", "-h", "-u", subprocess.getoutput("whoami"), "-o", "%j"],
                             capture_output=True, text=True, check=True).stdout.split()
    for queue in queues:
        if queue.stem in running:
            print(f"{queue.stem} is already in Slurm")
            continue
        previous = None
        for link in range(CHAIN):
            command = SBATCH + ["-J", queue.stem, "--parsable",
                                "-o", str(PROJECT / "bots/logs" / f"{queue.stem}.log")]
            if previous:
                command.append(f"--dependency=afterany:{previous}")
            previous = subprocess.run(command + [str(JOB), queue.stem], capture_output=True,
                                      text=True, check=True).stdout.strip().split(";")[0]
            print(f"{queue.stem}: job {previous} ({link + 1}/{CHAIN})")


def status():
    """Rebuild summary.csv and print the progress and the 10 best runs so far.

    Returns:
        None
    """
    subprocess.run([sys.executable, str(CODE / "bot.py"), "--summary", "--queue-dir", str(HERE),
                    "--out", str(OUT)], check=True)
    with open(OUT / "summary.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(f"{len(rows)} runs: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    done = sorted((r for r in rows if r["best_balanced_accuracy"]),
                  key=lambda r: -float(r["best_balanced_accuracy"]))
    for row in done[:10]:
        print(f"  {row['best_balanced_accuracy']}  {row['run']:<42} {row['status']:<9} "
              f"epochs {row['epochs_done']:>2}, {row['minutes_per_epoch']} min/epoch")


def main():
    """Parse the command line.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="bot_23_12: the grid of 23.12.2026")
    parser.add_argument("action", choices=("setup", "start", "status"))
    parser.add_argument("--gpus", type=int, default=2, help="setup: parallel queues / GPUs")
    args = parser.parse_args()
    {"setup": lambda: setup(args.gpus), "start": start, "status": status}[args.action]()


if __name__ == "__main__":
    main()
