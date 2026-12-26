"""
Training bot: works through a queue of training runs, one after the other, without supervision.

Every run is a separate train.py process that changes a few values of config_rose.yaml. The
test split is never used (train.py --no-test) and best.pt is chosen by val balanced accuracy.

Queue file (<bot>.queue, read again before every run, so runs can be added while it works):
    # comment
    <run name> | <code folder> | key=value key=value ...
e.g.
    2_weight_decay | code_v1 | weight_decay=0.001
The code folder (relative to the queue file) is a frozen copy of the project code, so editing
the project doesn't change runs that are still waiting.

Results: <out>/<bot>/<run name>/ with config.yaml, log.txt, history.json, best.pt, last.pt, the
graphs and status.json, plus one <out>/summary.csv for all bots. Training writes to the work
folder (a fast local disk); finished files are copied to <out> about once a minute.

  * A failed run is logged and the bot goes on with the next one.
  * After a restart, finished runs are skipped. A run that was interrupted starts over; its old
    folder is kept as <run name>_old1, _old2, ...
  * A run is not started if it would end later than --hours after the first start of any bot
    (<out>/first_start.txt), estimated from the time per epoch of the runs so far.

Usage (normally through bots/start_bots.sh):
    python bot.py Maors_bot --queue-dir bots --out runs/bots_602020 --work .
    python bot.py --summary --queue-dir bots --out runs/bots_602020        (only rebuild summary.csv)
    python bot.py --self-test
"""

import argparse
import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


CONFIG_NAME = "config_rose.yaml"
POLL_SECONDS = 30
MIN_FILE_AGE = 10          # seconds a file must be unchanged before it is copied mid-run
TIME_MARGIN = 1.1          # estimated run times are multiplied by this
LAST_EPOCHS = 5            # "last5" columns of the summary
SUMMARY_COLUMNS = ("bot", "run", "change", "status", "epochs_done", "best_epoch",
                   "best_balanced_accuracy", "last5_balanced_accuracy", "best_fight_accuracy",
                   "best_nonfight_accuracy", "clean_train_balanced_accuracy", "train_val_gap",
                   "last5_train_val_gap", "lowest_val_loss", "lowest_val_loss_epoch",
                   "run_hours", "minutes_per_epoch")


def log(message):
    """Print a message with the time.

    Args:
        message (str): Text.

    Returns:
        None
    """
    print(f"[{time.strftime('%d.%m %H:%M:%S')}] {message}", flush=True)


def read_queue(path):
    """Read a queue file.

    Args:
        path (Path): <bot>.queue.

    Returns:
        list of dict: name (str), code (Path, the code folder), changes (dict of str -> str).

    Raises:
        ValueError: If a line is malformed or a run name appears twice.
    """
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not parts[0] or any("=" not in c for c in parts[2].split()):
            raise ValueError(f"{path}: expected 'name | code folder | key=value ...', got {line!r}")
        runs.append({"name": parts[0], "code": (path.parent / parts[1]).resolve(),
                     "changes": dict(c.split("=", 1) for c in parts[2].split())})
    names = [run["name"] for run in runs]
    if len(set(names)) < len(names):
        raise ValueError(f"{path}: a run name appears twice in {names}")
    return runs


def read_json(path, default):
    """Read a JSON file.

    Args:
        path (Path): The file.
        default: Returned if the file is missing or unreadable.

    Returns:
        The content, or `default`.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_text(path, text):
    """Write a text file in one step, so that readers never see half of it.

    Args:
        path (Path): The file.
        text (str): Its content.

    Returns:
        None
    """
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def copy_results(source, target, everything):
    """Copy new or changed files of a run folder.

    Args:
        source (Path): Run folder in the work folder.
        target (Path): Run folder in the output folder.
        everything (bool): False = skip files changed in the last MIN_FILE_AGE seconds (they
            may be half written).

    Returns:
        bool: True if all files were copied; errors are logged, not raised.
    """
    try:
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            info, copy = path.stat(), target / path.name
            if copy.exists() and copy.stat().st_size == info.st_size and (
                    copy.stat().st_mtime >= info.st_mtime - 1):
                continue
            if everything or time.time() - info.st_mtime > MIN_FILE_AGE:
                part = target / f"{path.name}.part"
                shutil.copy2(path, part)
                os.replace(part, copy)
        return True
    except OSError as err:
        log(f"WARNING copying {source.name} failed, trying again later: {err}")
        return False


def move_aside(folder):
    """Rename an existing folder to <name>_old1, _old2, ..., so nothing is overwritten.

    Args:
        folder (Path): The folder; nothing happens if it doesn't exist.

    Returns:
        None
    """
    if folder.exists():
        number = 1
        while folder.with_name(f"{folder.name}_old{number}").exists():
            number += 1
        folder.rename(folder.with_name(f"{folder.name}_old{number}"))


def summary_row(bot, run, out):
    """Summary of one run, from its status.json and history.json.

    Args:
        bot (str): Bot name.
        run (dict): Queue entry.
        out (Path): Output folder.

    Returns:
        dict: The SUMMARY_COLUMNS; "" where there is no value yet.
    """
    folder = out / bot / run["name"]
    status, history = read_json(folder / "status.json", {}), read_json(folder / "history.json", [])
    row = dict.fromkeys(SUMMARY_COLUMNS, "")
    row.update(bot=bot, run=run["name"], status=status.get("status", "waiting"),
               change=" ".join(f"{k}={v}" for k, v in run["changes"].items()) or "none (baseline)",
               epochs_done=len(history))
    if status.get("seconds"):
        row["run_hours"] = round(status["seconds"] / 3600, 2)
    if history:
        best = [h for h in history if h["saved_best"]][-1]
        gaps = [h["train_eval_balanced_accuracy"] - h["val_balanced_accuracy"] for h in history]
        lowest = min(history, key=lambda h: h["val_loss"])
        values = {
            "best_balanced_accuracy": best["val_balanced_accuracy"],
            "last5_balanced_accuracy": statistics.mean(
                h["val_balanced_accuracy"] for h in history[-LAST_EPOCHS:]),
            "best_nonfight_accuracy": best["val_class_accuracy"][0],
            "best_fight_accuracy": best["val_class_accuracy"][1],
            "clean_train_balanced_accuracy": best["train_eval_balanced_accuracy"],
            "train_val_gap": gaps[best["epoch"] - 1],
            "last5_train_val_gap": statistics.mean(gaps[-LAST_EPOCHS:]),
            "lowest_val_loss": lowest["val_loss"]}
        row.update({key: round(value, 4) for key, value in values.items()})
        row.update(best_epoch=best["epoch"], lowest_val_loss_epoch=lowest["epoch"])
        if status.get("seconds"):
            row["minutes_per_epoch"] = round(status["seconds"] / 60 / len(history), 2)
    return row


def write_summary(queue_dir, out):
    """Rebuild <out>/summary.csv from the folders of all bots.

    Args:
        queue_dir (Path): Folder with the *.queue files.
        out (Path): Output folder.

    Returns:
        list of dict: The rows.
    """
    rows = [summary_row(path.stem, run, out)
            for path in sorted(queue_dir.glob("*.queue")) for run in read_queue(path)]
    part = out / f"summary.csv.{os.getpid()}.part"
    with open(part, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(part, out / "summary.csv")
    return rows


def relative_cost(changes):
    """Run time relative to the baseline: proportional to the frames per clip.

    Args:
        changes (dict): Config changes of the run.

    Returns:
        float: 1.0 for the baseline (n_segment 8).
    """
    return int(changes.get("n_segment", 8)) / 8


def estimate_seconds(run, queue_dir, out):
    """Estimated duration of a run, from the finished runs of all bots.

    Args:
        run (dict): Queue entry.
        queue_dir (Path): Folder with the *.queue files.
        out (Path): Output folder.

    Returns:
        float or None: Seconds including TIME_MARGIN; None if nothing has finished yet.
    """
    times = []
    for path in queue_dir.glob("*.queue"):
        for other in read_queue(path):
            status = read_json(out / path.stem / other["name"] / "status.json", {})
            if status.get("status") == "finished":
                times.append(status["seconds"] / relative_cost(other["changes"]))
    return statistics.median(times) * relative_cost(run["changes"]) * TIME_MARGIN if times else None


class Bot:
    """Runs one queue (see the module docstring).

    Args:
        name (str): Bot name; its queue is <queue_dir>/<name>.queue.
        queue_dir (Path): Folder with the queue files and the code folders.
        out (Path): Output folder, shared by all bots.
        work (Path): Folder that holds data/ and gets the results first (fast local disk).
        hours (float): No run may end later than this many hours after the first start.
    """

    def __init__(self, name, queue_dir, out, work, hours):
        self.name, self.queue_dir, self.out, self.work = (
            name, queue_dir.resolve(), out.resolve(), work.resolve())
        self.process = None
        self.out.mkdir(parents=True, exist_ok=True)
        start_file = self.out / "first_start.txt"
        if not start_file.exists():
            write_text(start_file, str(time.time()))
        self.deadline = float(start_file.read_text(encoding="utf-8")) + hours * 3600

    def _refresh_summary(self):
        try:
            write_summary(self.queue_dir, self.out)
        except (OSError, ValueError, KeyError, IndexError) as err:
            log(f"WARNING summary.csv not updated: {err!r}")

    def _unpack(self):
        """Unpack data that was added since the last run (only on the cluster machine)."""
        script = self.queue_dir / "unpack_stage.sh"
        if script.is_file():
            subprocess.run(["bash", str(script)], check=False)

    def train(self, run):
        """Do one run and wait for it.

        Args:
            run (dict): Queue entry.

        Returns:
            str: "finished" or "failed".
        """
        target = self.out / self.name / run["name"]
        local = self.work / "runs" / self.name / run["name"]
        move_aside(target)
        move_aside(local)
        local.mkdir(parents=True)
        target.mkdir(parents=True)
        command = [sys.executable, "-u", str(run["code"] / "train.py"),
                   "--config", str(run["code"] / CONFIG_NAME), "--no-test",
                   "--set", "select_by=balanced_accuracy", f"checkpoint_dir={local}",
                   f"results_dir={local}", *(f"{k}={v}" for k, v in run["changes"].items())]
        start = time.time()
        state = {"status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "host": os.uname().nodename, "code": run["code"].name, "command": command}

        def update(status, everything=False):
            state.update(status=status, seconds=time.time() - start)
            (local / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
            done = copy_results(local, target, everything)
            if not everything:   # status.json is always "just changed": write it directly
                try:
                    write_text(target / "status.json", json.dumps(state, indent=2))
                except OSError as err:
                    log(f"WARNING status not written: {err}")
            self._refresh_summary()
            return done

        with open(local / "log.txt", "w", encoding="utf-8") as output:
            self.process = subprocess.Popen(command, cwd=self.work, stdout=output,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            self.state_update = update
            last_update = 0.0
            while self.process.poll() is None:
                if time.time() - last_update > 2 * POLL_SECONDS:
                    update("running")
                    last_update = time.time()
                try:
                    self.process.wait(POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
        code, self.process = self.process.returncode, None
        state["exit_code"] = code
        result = "finished" if code == 0 else "failed"
        for _ in range(20):                       # the output disk may be away for a moment
            if update(result, everything=True):
                break
            time.sleep(POLL_SECONDS)
        if code != 0:
            tail = (local / "log.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
            log(f"{run['name']} FAILED (exit code {code}); end of its log:\n{tail}")
        return result

    def stop(self, signum, frame):
        """Signal handler (scancel, Ctrl+C): stop the training process and leave.

        Args:
            signum (int): Signal number.
            frame: Unused.

        Returns:
            None
        """
        log(f"signal {signum}: stopping")
        if self.process is not None:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.state_update("interrupted", everything=True)
        sys.exit(1)

    def work_through_queue(self):
        """Do all runs of the queue that are not finished yet.

        Returns:
            None
        """
        log(f"{self.name} on {os.uname().nodename}; runs must end before "
            f"{time.strftime('%d.%m %H:%M', time.localtime(self.deadline))}")
        handled = set()
        while True:
            self._unpack()
            waiting = [run for run in read_queue(self.queue_dir / f"{self.name}.queue")
                       if run["name"] not in handled]
            if not waiting:
                break
            run = waiting[0]
            handled.add(run["name"])
            folder = self.out / self.name / run["name"]
            if read_json(folder / "status.json", {}).get("status") == "finished":
                log(f"{run['name']}: already finished, skipped")
                continue
            needed = estimate_seconds(run, self.queue_dir, self.out)
            left = self.deadline - time.time()
            if left <= 0 or (needed is not None and needed > left):
                log(f"{run['name']}: not started, needs about {(needed or 0) / 3600:.1f} h, "
                    f"{left / 3600:.1f} h left")
                move_aside(folder)
                folder.mkdir(parents=True)
                write_text(folder / "status.json", json.dumps({"status": "not started: no time"}))
                self._refresh_summary()
                continue
            log(f"{run['name']}: start {run['changes'] or '(baseline)'}" +
                (f", about {needed / 3600:.1f} h" if needed else ""))
            try:
                log(f"{run['name']}: {self.train(run)}")
            except OSError as err:
                log(f"{run['name']}: FAILED, {err!r}")
        self._refresh_summary()
        log("queue is empty, done")


def _self_test():
    """Run small queues on fake data: results, a failing run, restart, and the time limit.

    Returns:
        None
    """
    import yaml  # type: ignore[import-not-found,import-untyped]
    from utils import make_dummy_dataset

    global POLL_SECONDS
    POLL_SECONDS = 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        queue_dir, out, work = tmp / "bots", tmp / "out", tmp / "work"
        code = queue_dir / "code"
        code.mkdir(parents=True)
        for path in Path(__file__).resolve().parent.glob("*.py"):
            shutil.copy(path, code)
        make_dummy_dataset(work / "data", videos_per_class=3, num_frames=8)
        cfg = yaml.safe_load((Path(__file__).resolve().parent / CONFIG_NAME).read_text(
            encoding="utf-8"))
        cfg.update(frames_dir="data/frames", splits_dir="data/splits", arch="small", n_segment=4,
                   image_size=64, pretrained=False, batch_size=2, num_workers=0, epochs=2,
                   split_shares=[])   # the fake data has no 60/20/20 split
        (code / CONFIG_NAME).write_text(yaml.safe_dump(cfg), encoding="utf-8")

        # 1) read_queue: comments, changes, malformed lines
        queue = queue_dir / "A_bot.queue"
        queue.write_text("# runs\n0_base | code |\n1_bad | code | lr=abc\n"
                         "2_seed | code | seed=1 lr=0.005  # comment\n", encoding="utf-8")
        runs = read_queue(queue)
        assert [r["name"] for r in runs] == ["0_base", "1_bad", "2_seed"], runs
        assert runs[2]["changes"] == {"seed": "1", "lr": "0.005"} and runs[0]["changes"] == {}, runs
        (tmp / "bad.queue").write_text("1 | code | seed\n", encoding="utf-8")
        try:
            read_queue(tmp / "bad.queue")
            raise RuntimeError("expected ValueError for a malformed queue")
        except ValueError:
            pass
        print("[1] read_queue ... OK")

        # 2) a failing run doesn't stop the queue; every run has its files; test is not used
        Bot("A_bot", queue_dir, out, work, hours=1).work_through_queue()
        with open(out / "summary.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [r["status"] for r in rows] == ["finished", "failed", "finished"], rows
        for name in ("0_base", "2_seed"):
            files = {p.name for p in (out / "A_bot" / name).iterdir()}
            assert {"config.yaml", "log.txt", "history.json", "best.pt", "last.pt",
                    "status.json", "learning_curves.png"} <= files, f"{name}: {files}"
            assert "test_metrics.json" not in files, "the test split was used"
            assert not any(f.endswith(".part") for f in files), f"{name}: {files}"
        saved = yaml.safe_load((out / "A_bot/2_seed/config.yaml").read_text(encoding="utf-8"))
        assert (saved["seed"], saved["lr"], saved["select_by"]) == (1, 0.005, "balanced_accuracy")
        assert (rows[0]["epochs_done"], rows[1]["epochs_done"]) == ("2", "0"), rows
        assert 0 <= float(rows[0]["best_balanced_accuracy"]) <= 1, rows[0]
        print("[2] queue with a failing run ... OK")

        # 3) restart: finished runs are kept, an interrupted one starts over, its files are kept
        before = (out / "A_bot/0_base/best.pt").stat().st_mtime_ns
        write_text(out / "A_bot/2_seed/status.json", json.dumps({"status": "interrupted"}))
        Bot("A_bot", queue_dir, out, work, hours=1).work_through_queue()
        assert (out / "A_bot/0_base/best.pt").stat().st_mtime_ns == before, "finished run redone"
        assert read_json(out / "A_bot/2_seed/status.json", {})["status"] == "finished"
        assert (out / "A_bot/2_seed_old1/best.pt").is_file(), "old files were lost"
        print("[3] restart ... OK")

        # 4) a run that doesn't fit in the remaining time is not started
        status = read_json(out / "A_bot/0_base/status.json", {})
        for name in ("0_base", "2_seed"):
            write_text(out / f"A_bot/{name}/status.json", json.dumps(dict(status, seconds=7200)))
        (queue_dir / "B_bot.queue").write_text("long | code | n_segment=16\n", encoding="utf-8")
        assert abs(estimate_seconds({"changes": {"n_segment": "16"}}, queue_dir, out)
                   - 2 * 7200 * TIME_MARGIN) < 1, "n_segment 16 should count double"
        Bot("B_bot", queue_dir, out, work, hours=3).work_through_queue()
        assert [r["status"] for r in write_summary(queue_dir, out)] == [
            "finished", "failed", "finished", "not started: no time"], "time limit ignored"
        print("[4] time limit ... OK")

    print("All 4 checks passed.")


def main():
    """Parse the command line and run the bot (or the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Work through a queue of training runs")
    parser.add_argument("name", nargs="?", help="bot name; its queue is <queue-dir>/<name>.queue")
    parser.add_argument("--queue-dir", default="bots", help="folder with the queue files")
    parser.add_argument("--out", default="runs/bots_602020",
                        help="output folder, shared by all bots")
    parser.add_argument("--work", default=".", help="folder that holds data/ (fast disk)")
    parser.add_argument("--hours", type=float, default=20,
                        help="runs must end within this many hours of the first start")
    parser.add_argument("--summary", action="store_true", help="only rebuild summary.csv")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.summary:
        for row in write_summary(Path(args.queue_dir), Path(args.out)):
            print(f"{row['bot']:<12} {row['run']:<24} {row['status']:<22} "
                  f"epochs {row['epochs_done']:<3} best balanced {row['best_balanced_accuracy']}")
        return
    if args.name is None:
        parser.error("give the name of the bot (or --self-test)")
    bot = Bot(args.name, Path(args.queue_dir), Path(args.out), Path(args.work), args.hours)
    signal.signal(signal.SIGTERM, bot.stop)
    signal.signal(signal.SIGINT, bot.stop)
    bot.work_through_queue()


if __name__ == "__main__":
    main()
