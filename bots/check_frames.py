"""Cluster machine: check that the local disk holds every frame listed in the split CSVs."""
import csv
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
missing = total = 0
for path in sorted((root / "data/rose_splits").glob("*.csv")):
    for row in csv.DictReader(open(path, newline="", encoding="utf-8")):
        folder = root / "data/rose_frames" / row["video_id"]
        sizes = {e.name: e.stat().st_size for e in os.scandir(folder)} if folder.is_dir() else {}
        for i in range(int(row["num_frames"])):
            total += 1
            missing += sizes.get(f"{i:06d}.jpg", 0) == 0
print(f"frames listed in the CSVs: {total}, missing or empty: {missing}")
sys.exit(missing > 0)
