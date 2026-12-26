"""Cluster machine: copy the split and all its train and val frames to the local disk.

Many readers, because the project disk is slow with small files. Files that were copied before
are skipped. Most clips of the 60/20/20 split are links to the frames of the old split; those
that are on the local disk already (data/rose_frames, or under another set) are linked, not copied again. Files
the machine can't read are listed in <target>/unreadable_frames.txt; they have to come from an
archive in bots/stage (packed on the login machine, see pack_stage.sh).
Usage: python copy_frames.py <target folder>
"""
import csv
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path("/ugproj/visl-prj10637")
WORK = Path(sys.argv[1])
FRAMES = os.environ.get("BOT_FRAMES", "data/rose_frames_602020")    # bot_23_12 sets both
SPLITS = os.environ.get("BOT_SPLITS", "data/rose_splits_602020")


def copy_clip(clip):
    """Copy one clip folder; returns (files copied or present, files that can't be read)."""
    good, bad = 0, []
    source, target_dir = (PROJECT / FRAMES / clip).resolve(), WORK / FRAMES / clip
    local_dirs = [WORK / source.relative_to(PROJECT.resolve()),   # the same frames, copied earlier
                  *(WORK / FRAMES / s / clip.split("/", 1)[1] for s in ("train", "val", "test"))]
    local_dirs = [folder for folder in local_dirs if folder != target_dir and folder.is_dir()]
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in os.listdir(source):
        target = target_dir / name
        try:
            if not target.exists():
                local = [d / name for d in local_dirs
                         if (d / name).exists() and (d / name).stat().st_size]
                if local:
                    os.link(local[0], target)
                else:
                    shutil.copyfile(source / name, f"{target}.part")
                    os.replace(f"{target}.part", target)
            good += 1
        except OSError:
            bad.append(f"{clip}/{name}")
    return good, bad


(WORK / SPLITS).mkdir(parents=True, exist_ok=True)
clips = set()
for name in ("train.csv", "val.csv", "test.csv", "same_footage.csv"):
    path = PROJECT / SPLITS / name
    if name in ("train.csv", "val.csv"):             # the others: only for the check of the split
        with open(path, newline="", encoding="utf-8") as f:
            clips.update(row["video_id"] for row in csv.DictReader(f))
    shutil.copyfile(path, WORK / SPLITS / f"{name}.part")
    os.replace(WORK / SPLITS / f"{name}.part", WORK / SPLITS / name)
with ThreadPoolExecutor(max_workers=64) as pool:
    results = list(pool.map(copy_clip, sorted(clips)))
unreadable = [name for _, bad in results for name in bad]
(WORK / "unreadable_frames.txt").write_text("".join(f"{n}\n" for n in unreadable))
print(f"{len(clips)} clips, {sum(good for good, _ in results)} frames, {len(unreadable)} unreadable")
