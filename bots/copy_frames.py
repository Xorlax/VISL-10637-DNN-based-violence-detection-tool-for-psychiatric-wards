"""Cluster machine: copy all frames listed in the split CSVs (without test) to the local disk.

Many readers, because the project disk is slow with small files. Files that were copied before
are skipped. Files the machine can't read are listed in <target>/unreadable_frames.txt; they have
to come from an archive in bots/stage (packed on the login machine).
Usage: python copy_frames.py <target folder>
"""
import csv
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path("/ugproj/visl-prj10637")
SOURCE = PROJECT / "data/rose_frames"
TARGET = Path(sys.argv[1]) / "data/rose_frames"


def copy_clip(clip):
    """Copy one clip folder; returns (files copied or present, files that can't be read)."""
    good, bad = 0, []
    (TARGET / clip).mkdir(parents=True, exist_ok=True)
    for name in os.listdir(SOURCE / clip):
        target = TARGET / clip / name
        try:
            if not target.exists():
                shutil.copyfile(SOURCE / clip / name, f"{target}.part")
                os.replace(f"{target}.part", target)
            good += 1
        except OSError:
            bad.append(f"{clip}/{name}")
    return good, bad


splits = Path(sys.argv[1]) / "data/rose_splits"
splits.mkdir(parents=True, exist_ok=True)
clips = set()
for name in ("train.csv", "val.csv", "train_nonfight_pool.csv"):
    path = PROJECT / "data/rose_splits" / name
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as f:
            clips.update(row["video_id"] for row in csv.DictReader(f))
        shutil.copyfile(path, splits / f"{name}.part")
        os.replace(splits / f"{name}.part", splits / name)
with ThreadPoolExecutor(max_workers=64) as pool:
    results = list(pool.map(copy_clip, sorted(clips)))
unreadable = [name for _, bad in results for name in bad]
(Path(sys.argv[1]) / "unreadable_frames.txt").write_text("".join(f"{n}\n" for n in unreadable))
print(f"{len(clips)} clips, {sum(good for good, _ in results)} frames, {len(unreadable)} unreadable")
