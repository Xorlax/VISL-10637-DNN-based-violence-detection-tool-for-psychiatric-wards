"""
Extract the frames of an existing split again, with another frames_per_video, into new folders.

The split itself (which clip is in train, val or test) is NOT changed: the clips listed in
--from-splits are taken as they are. Only the frames are new, so models trained on the old and
the new frames are compared on the same clips.

Reads:
    <from-splits>/{train,val,test}.csv        the split (video_id, label, num_frames)
    <from-splits>/same_footage.csv, videos.csv  copied unchanged (if present)
    *.mp4 under the --clips-dirs              found by clip name (e.g. fight_0002_t0007500)
Writes (the config's frames_dir and splits_dir, which must be new folders):
    <frames_dir>/<video_id>/000000.jpg ...    up to frames_per_video frames per clip
                                              (clips with fewer frames keep all of them)
    <splits_dir>/{train,val,test}.csv         same rows, with the new num_frames; written last

Clips whose frame folder is complete are skipped, so an interrupted run can be started again.

Usage:
    python reextract_frames.py --config config_rose.yaml --from-splits data/rose_splits_602020
    python reextract_frames.py --self-test
"""

import argparse
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dataset import SPLIT_NAMES, read_split_csv
from prepare_data import extract_frames
from utils import FRAME_NAME_FORMAT, load_config, write_dummy_video, write_split_csv


CLIPS_DIRS = ("data/rose_clips", "data/rose_clips_602020", "data/rose_clips_pool")
COPIED_FILES = ("same_footage.csv", "videos.csv")
WORKERS = 12
DONE_NAME = ".done"   # in a clip's frame folder: its frames are complete (holds their count)


def find_clips(clips_dirs):
    """Map every clip name to its video file (.mp4, or .avi as in the self-test).

    Args:
        clips_dirs (list of str): Folders searched recursively for *.mp4 and *.avi.

    Returns:
        dict: clip name (file name without .mp4) -> Path.

    Raises:
        ValueError: If two different files have the same clip name.
    """
    found = {}
    for folder in clips_dirs:
        for path in sorted(p for ext in ("*.mp4", "*.avi") for p in Path(folder).rglob(ext)):
            if found.setdefault(path.stem, path) != path:
                raise ValueError(f"clip {path.stem} exists twice: {found[path.stem]} and {path}")
    return found


def extract_one(job):
    """Extract the frames of one clip (worker function), unless it is already done.

    Args:
        job (tuple): (video_path (Path), out_dir (Path), frames_per_video (int),
            short_side (int)).

    Returns:
        int: Number of frames in out_dir.
    """
    video_path, out_dir, frames_per_video, short_side = job
    done = out_dir / DONE_NAME
    if done.is_file():
        return int(done.read_text())
    if out_dir.exists():              # left over from an interrupted run
        shutil.rmtree(out_dir)
    count = extract_frames(video_path, out_dir, frames_per_video, short_side)
    done.write_text(str(count))
    return count


def reextract(cfg, from_splits, clips_dirs=CLIPS_DIRS, workers=WORKERS):
    """Extract the frames of every clip of the split and write the new split CSVs.

    Args:
        cfg (dict): Config (frames_dir, splits_dir, frames_per_video, frame_short_side).
        from_splits (str or Path): Folder of the existing split.
        clips_dirs (list of str): Where the clips' mp4 files are.
        workers (int): Parallel processes.

    Returns:
        dict: split name -> number of clips.

    Raises:
        FileExistsError: If splits_dir already holds a split, or is the old split.
        FileNotFoundError: If a clip of the split has no mp4 file.
    """
    from_splits, splits_dir = Path(from_splits), Path(cfg["splits_dir"])
    frames_dir = Path(cfg["frames_dir"])
    if splits_dir.resolve() == from_splits.resolve() or (splits_dir / "train.csv").exists():
        raise FileExistsError(f"{splits_dir} already holds a split; choose a new splits_dir")
    rows = {name: read_split_csv(from_splits / f"{name}.csv") for name in SPLIT_NAMES}
    clips = find_clips(clips_dirs)
    missing = [v for r in rows.values() for v, _, _ in r if v.rsplit("/", 1)[-1] not in clips]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips have no mp4, e.g. {missing[:3]}")

    jobs = [(clips[v.rsplit("/", 1)[-1]], frames_dir / v, cfg["frames_per_video"],
             cfg["frame_short_side"]) for r in rows.values() for v, _, _ in r]
    print(f"extracting {len(jobs)} clips, up to {cfg['frames_per_video']} frames each, "
          f"into {frames_dir} ({workers} processes)")
    counts = []
    with ProcessPoolExecutor(workers) as pool:
        for i, count in enumerate(pool.map(extract_one, jobs, chunksize=8), 1):
            counts.append(count)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} clips", flush=True)

    # check every frame file, then write the CSVs (last, so a broken run leaves no split)
    count_of = {str(job[1]): count for job, count in zip(jobs, counts)}
    for job in jobs:
        last = job[1] / FRAME_NAME_FORMAT.format(count_of[str(job[1])] - 1)
        if not last.is_file() or last.stat().st_size == 0:
            raise RuntimeError(f"frame file missing or empty: {last}")
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name in COPIED_FILES:
        if (from_splits / name).is_file():
            shutil.copy2(from_splits / name, splits_dir / name)
    for name, split_rows in rows.items():
        write_split_csv(splits_dir / f"{name}.csv",
                        [(v, label, count_of[str(frames_dir / v)]) for v, label, _ in split_rows])
    by_count = {}
    for count in counts:
        by_count[count] = by_count.get(count, 0) + 1
    print(f"frames per clip: {dict(sorted(by_count.items()))}; split written to {splits_dir}")
    return {name: len(r) for name, r in rows.items()}


def _self_test():
    """Re-extract a tiny fake split (CPU, a few seconds).

    Returns:
        None
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old = tmp / "old_splits"
        old.mkdir()
        lengths = {"train": [("train/Fight/a_t0", 1, 40), ("train/NonFight/a_t1", 0, 20)],
                   "val": [("val/Fight/b_t0", 1, 30)], "test": [("test/NonFight/c_t0", 0, 30)]}
        for name, split_rows in lengths.items():
            write_split_csv(old / f"{name}.csv", [(v, label, 8) for v, label, _ in split_rows])
            for v, _, n in split_rows:
                write_dummy_video(tmp / "clips" / f"{v}.avi", n, 36, 48)
        (old / "same_footage.csv").write_text("video_a,video_b\n", encoding="utf-8")
        cfg = {"frames_dir": str(tmp / "frames"), "splits_dir": str(tmp / "new_splits"),
               "frames_per_video": 25, "frame_short_side": 32}

        # 1) every clip gets min(25, its length) frames, the split stays the same
        assert reextract(cfg, old, [str(tmp / "clips")], workers=2) == {
            "train": 2, "val": 1, "test": 1}
        new = {name: read_split_csv(tmp / "new_splits" / f"{name}.csv") for name in SPLIT_NAMES}
        assert new["train"] == [("train/Fight/a_t0", 1, 25), ("train/NonFight/a_t1", 0, 20)], new
        assert len(list((tmp / "frames" / "train/Fight/a_t0").glob("*.jpg"))) == 25
        assert (tmp / "new_splits" / "same_footage.csv").is_file()
        print("[1] reextract ... OK")

        # 2) an existing split is never overwritten; a missing clip fails before any work
        for bad_cfg, clips_dirs in ((cfg, [str(tmp / "clips")]),
                                    (dict(cfg, splits_dir=str(tmp / "x")), [str(tmp / "none")])):
            try:
                reextract(bad_cfg, old, clips_dirs, workers=1)
                raise RuntimeError("expected an error")
            except (FileExistsError, FileNotFoundError):
                pass
        print("[2] existing split / missing clips rejected ... OK")
    print("All 2 checks passed.")


def main():
    """Parse the command line and re-extract (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Re-extract the frames of an existing split")
    parser.add_argument("--config", default="config_rose.yaml",
                        help="config with the NEW frames_dir, splits_dir and frames_per_video")
    parser.add_argument("--from-splits", help="folder of the existing split")
    parser.add_argument("--clips-dirs", nargs="+", default=list(CLIPS_DIRS),
                        help="folders with the clips' mp4 files")
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel processes")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.from_splits:
        parser.error("--from-splits is required")
    reextract(load_config(args.config), args.from_splits, args.clips_dirs, args.workers)


if __name__ == "__main__":
    main()
