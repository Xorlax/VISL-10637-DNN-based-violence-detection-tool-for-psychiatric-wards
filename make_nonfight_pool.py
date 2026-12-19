"""
Collect ALL NonFight windows of the ROSE train videos, for the config key nonfight_pool.

make_clips.py takes at most 17 clips from one train video, so most NonFight windows of the
long videos are not used. This script cuts the missing ones with the same settings (windows,
distance to fights, encoding, frames), and lists all of them, old and new, in
    <splits_dir>/train_nonfight_pool.csv        (same columns as train.csv)
The new frames go to <frames_dir>/train_pool/NonFight/, the new clips to --clips-dir. Existing
files are not changed. Only videos of the train split are used. With nonfight_pool set,
train.py draws different NonFight windows from this list every epoch, as many per video as
train.csv has.

Existing clips and frames are skipped, so an interrupted run can be started again. Needs ffmpeg.

Usage:
    python make_nonfight_pool.py --config config_rose.yaml
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import make_clips
from dataset import read_split_csv
from prepare_data import extract_frames
from utils import load_config, write_split_csv


POOL_SPLIT = "train_pool"


def make_pool(cfg, source_dir, groundtruth, clips_dir, workers):
    """Cut the missing windows, extract their frames and write the pool CSV.

    Args:
        cfg (dict): Config (frames_dir, splits_dir, classes, frames_per_video,
            frame_short_side).
        source_dir (Path): Folder with the long videos.
        groundtruth (Path): groundtruth.json.
        clips_dir (Path): Folder for the new .mp4 clips.
        workers (int): Videos processed at the same time.

    Returns:
        list of tuple: (video_id, label, num_frames), the rows of the CSV.

    Raises:
        RuntimeError: If clips could not be cut, or a NonFight clip of train.csv is not among
            the planned windows (then the settings of make_clips.py have changed).
    """
    frames_dir, splits_dir = Path(cfg["frames_dir"]), Path(cfg["splits_dir"])
    label = cfg["classes"].index(make_clips.NONFIGHT_CLASS)
    rows = {Path(row[0]).name: row for row in read_split_csv(splits_dir / "train.csv")
            if row[1] == label}                                     # the clips in use already

    database = {name: entry for name, entry in json.loads(
        groundtruth.read_text(encoding="utf-8"))["database"].items()
        if make_clips.SUBSET_TO_SPLIT.get(entry.get("subset")) == "train"}
    videos = make_clips.check_sources(source_dir, database)
    settings = make_clips.build_settings(max_clips_per_video_train=None,
                                         balance_train_classes=False)
    plan = [clip for clip in make_clips.plan_all_clips(videos, clips_dir, settings)
            if clip["label"] == make_clips.NONFIGHT_CLASS]
    missing = set(rows) - {clip["out_path"].stem for clip in plan}
    if missing:
        raise RuntimeError(f"{len(missing)} clips of train.csv are not planned: {sorted(missing)[:5]}")
    new = [clip for clip in plan if clip["out_path"].stem not in rows]
    print(f"NonFight windows of the train videos: {len(plan)}, in use {len(rows)}, new {len(new)}")

    problems = make_clips.cut_all_clips(new, settings["clip_seconds"], workers)
    if problems:
        raise RuntimeError(f"{len(problems)} clips could not be cut, e.g. {problems[:3]}")

    def extract(clip):
        name = clip["out_path"].stem
        folder = frames_dir / POOL_SPLIT / make_clips.NONFIGHT_CLASS / name
        if not folder.is_dir():
            part = folder.with_name(f"{name}.part")
            if part.is_dir():                         # left over from an interrupted run
                for path in part.iterdir():
                    path.unlink()
                part.rmdir()
            extract_frames(clip["out_path"], part, cfg["frames_per_video"],
                           cfg["frame_short_side"])
            part.rename(folder)
        return (folder.relative_to(frames_dir).as_posix(), label, len(list(folder.iterdir())))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(extract, new):
            rows[Path(row[0]).name] = row
    result = [rows[name] for name in sorted(rows)]
    write_split_csv(splits_dir / "train_nonfight_pool.csv", result)
    print(f"saved {splits_dir / 'train_nonfight_pool.csv'}: {len(result)} clips")
    return result


def main():
    """Parse the command line and make the pool.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Collect all NonFight train windows")
    parser.add_argument("--config", default="config_rose.yaml", help="path to the YAML config")
    parser.add_argument("--source", default="ROSE_mpeg", help="folder with the long videos")
    parser.add_argument("--groundtruth", default="groundtruth.json", help="annotation file")
    parser.add_argument("--clips-dir", default="data/rose_clips_pool", help="folder for new clips")
    parser.add_argument("--workers", type=int, default=4, help="videos processed at a time")
    args = parser.parse_args()
    make_pool(load_config(args.config), Path(args.source), Path(args.groundtruth),
              Path(args.clips_dir), args.workers)


if __name__ == "__main__":
    main()
