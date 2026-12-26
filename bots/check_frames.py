"""Cluster machine: check that the local disk holds every train and val frame of the split."""
import csv
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
FRAMES = os.environ.get("BOT_FRAMES", "data/rose_frames_602020")    # bot_23_12 sets both
SPLITS = os.environ.get("BOT_SPLITS", "data/rose_splits_602020")
missing = total = 0
for path in (root / SPLITS / name for name in ("train.csv", "val.csv")):
    for row in csv.DictReader(open(path, newline="", encoding="utf-8")):
        folder = root / FRAMES / row["video_id"]
        sizes = {e.name: e.stat().st_size for e in os.scandir(folder)} if folder.is_dir() else {}
        for i in range(int(row["num_frames"])):
            total += 1
            missing += sizes.get(f"{i:06d}.jpg", 0) == 0
print(f"frames listed in the CSVs: {total}, missing or empty: {missing}")
sys.exit(missing > 0)
