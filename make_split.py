"""
Make the project's own train / val / test split from ALL clips of the long videos.

Rules (checked by dataset.check_split, here and again by train.py and test.py):
  * 60 % of the clips are train, 20 % val, 20 % test (config key split_shares);
  * the Fight / NonFight ratio is the same in all three sets;
  * all clips of one source video are in the same set, so no model is tested on a scene it
    was trained on;
  * long videos that show the same footage (the same fight uploaded twice, listed in
    same_footage.csv) count as one video, so they are in the same set too.

Nothing is thrown away: the limit per train video and the 1:1 balancing of make_clips.py are
switched off, all its other settings (window length, labels, encoding) stay the same. The "subset"
field of groundtruth.json (the official ROSE split) is ignored.

Output (all in new folders, the old split is not changed):
    <frames_dir>/<set>/<class>/<clip>    frames. Clips that the old split already has are links
                                         to its frame folders, so DON'T delete those.
    <splits_dir>/{train,val,test}.csv    the split, same columns as before
    <splits_dir>/videos.csv              source video -> set, with its number of clips
    <splits_dir>/same_footage.csv        copy of the list, for the check
    <clips-dir>/<set>/<class>/*.mp4      only the clips that didn't exist yet

The split is made once and then stays fixed, otherwise models can't be compared. The script
therefore refuses to overwrite an existing split. The CSVs are written last, after every frame
file was checked; an interrupted run can simply be started again.

Usage:
    python make_split.py --config config_rose.yaml --dry-run    (plan only, writes nothing)
    python make_split.py --config config_rose.yaml
    python make_split.py --self-test
"""

import argparse
import csv
import functools
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import make_clips
from dataset import (SAME_FOOTAGE_NAME, SPLIT_NAMES, check_split, read_same_footage,
                     read_split_csv, source_video)
from prepare_data import extract_frames
from utils import FRAME_NAME_FORMAT, load_config, write_split_csv


IO_THREADS = 32      # for links and file checks (the project disk is slow with small files)


def assign_videos(counts, shares, seed):
    """Assign every source video to a set, so that the sets get their share of both classes.

    Greedy: the videos with the most clips first, each to the set with the most room left for
    its clips. The many small videos at the end even out the differences.

    Args:
        counts (dict): source video -> [clips of class 0, clips of class 1].
        shares (dict): set name -> share of all clips, e.g. {"train": 0.6, ...}.
        seed (int): Seed for the order of equally large videos and for ties.

    Returns:
        dict: source video -> set name.
    """
    rng = random.Random(seed)
    totals = [sum(c[label] for c in counts.values()) for label in (0, 1)]
    room = {name: [total * share for total in totals] for name, share in shares.items()}

    def fit(name, video):
        # room left in the set, relative to its size, weighted with the video's clips
        return sum(counts[video][label] * room[name][label] / (totals[label] * shares[name])
                   for label in (0, 1))

    assignment = {}
    for video in sorted(sorted(counts), key=lambda v: (-sum(counts[v]), rng.random())):
        best = max(shares, key=lambda name: (fit(name, video), rng.random()))
        assignment[video] = best
        for label in (0, 1):
            room[best][label] -= counts[video][label]
    return assignment


def assign_groups(counts, pairs, shares, seed):
    """Like assign_videos, but videos with the same footage always go to the same set.

    Args:
        counts (dict): source video -> [clips of class 0, clips of class 1].
        pairs (list of tuple): (video_a, video_b) with the same footage; chains are followed.
        shares (dict): set name -> share of all clips.
        seed (int): Seed, see assign_videos.

    Returns:
        dict: source video -> set name.

    Raises:
        ValueError: If a pair names a video without clips (probably a typo).
    """
    unknown = sorted({video for pair in pairs for video in pair} - set(counts))
    if unknown:
        raise ValueError(f"videos with the same footage that have no clips: {unknown}")
    group = {video: video for video in counts}       # video -> name of its group
    for a, b in pairs:
        old, new = group[a], group[b]
        group = {video: new if name == old else name for video, name in group.items()}
    totals = {}
    for video, name in group.items():
        total = totals.setdefault(name, [0, 0])
        for label in (0, 1):
            total[label] += counts[video][label]
    assignment = assign_videos(totals, shares, seed)
    return {video: assignment[name] for video, name in group.items()}


def plan_clips(source_dir, groundtruth, classes, workers):
    """Plan every clip the source videos can give, without limit and balancing.

    Args:
        source_dir (Path): Folder with the long videos.
        groundtruth (Path): groundtruth.json.
        classes (list of str): Class names; list index = label.
        workers (int): Videos probed at the same time.

    Returns:
        list of dict: Clips from make_clips.plan_all_clips, plus "name" (file name without
            extension) and "label_index" (int).
    """
    # check_sources probes one video after the other; probe them in parallel beforehand
    make_clips.probe_video = functools.lru_cache(maxsize=None)(make_clips.probe_video)

    def warm_up(path):
        try:
            make_clips.probe_video(path)
        except RuntimeError:
            pass                                   # check_sources reports it

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(warm_up, sorted(p for p in source_dir.iterdir()
                                      if p.suffix.lower() in make_clips.VIDEO_EXTENSIONS)))
    database = json.loads(groundtruth.read_text(encoding="utf-8"))["database"]
    videos = make_clips.check_sources(source_dir, database)
    settings = make_clips.build_settings(max_clips_per_video_train=None,
                                         balance_train_classes=False)
    if settings["train_stride"] != settings["eval_stride"]:
        raise ValueError("train and eval stride differ: the windows would depend on the old split")
    plan = make_clips.plan_all_clips(videos, Path("."), settings)
    for clip in plan:
        clip["name"] = clip["out_path"].stem
        clip["label_index"] = classes.index(clip["label"])
    names = {clip["name"] for clip in plan}
    if len(names) < len(plan):
        raise ValueError(f"{len(plan) - len(names)} clips have the same name as another one")
    return plan


def read_existing(splits_dir, plan):
    """List the clips whose frames exist already (the old split and its NonFight pool).

    Args:
        splits_dir (Path): Folder with the old CSVs.
        plan (list of dict): From plan_clips().

    Returns:
        dict: clip name -> (video_id, label, num_frames).

    Raises:
        ValueError: If an old clip is not planned or has another label (then the settings of
            make_clips.py have changed, and old and new clips would not match).
    """
    rows = {}
    for path in sorted(splits_dir.glob("*.csv")):
        rows.update({row[0].rsplit("/", 1)[-1]: row for row in read_split_csv(path)})
    labels = {clip["name"]: clip["label_index"] for clip in plan}
    wrong = sorted(name for name, row in rows.items() if labels.get(name) != row[1])
    if wrong:
        raise ValueError(f"{len(wrong)} old clips don't fit the plan, e.g. {wrong[:3]}")
    return rows


def add_frames(clip, existing, old_frames_dir, frames_dir, cfg):
    """Put the frames of one clip into the new frames folder: a link, or newly extracted.

    Args:
        clip (dict): Planned clip with "name", "label_index", "video_id", "out_path".
        existing (dict): From read_existing().
        old_frames_dir (Path): Frames of the old split.
        frames_dir (Path): Frames of the new split.
        cfg (dict): Config (frames_per_video, frame_short_side).

    Returns:
        tuple: (video_id, label, num_frames), the CSV row.

    Raises:
        RuntimeError: If a frame file is missing or empty, or a link points elsewhere.
    """
    folder = frames_dir / clip["video_id"]
    old = existing.get(clip["name"])
    if old:
        target = os.path.relpath(old_frames_dir / old[0], folder.parent)
        if not folder.is_symlink():
            folder.symlink_to(target, target_is_directory=True)
        elif os.readlink(folder) != target:
            raise RuntimeError(f"{folder} links to {os.readlink(folder)}, expected {target}")
    elif not folder.is_dir():
        part = folder.with_name(f"{folder.name}.part")
        if part.is_dir():                             # left over from an interrupted run
            shutil.rmtree(part)
        extract_frames(clip["out_path"], part, cfg["frames_per_video"], cfg["frame_short_side"])
        part.rename(folder)

    sizes = {entry.name: entry.stat().st_size for entry in os.scandir(folder)}
    num_frames = old[2] if old else len(sizes)
    bad = [i for i in range(num_frames) if not sizes.get(FRAME_NAME_FORMAT.format(i))]
    if bad or len(sizes) != num_frames or num_frames < 1:
        raise RuntimeError(f"{folder}: {len(sizes)} files, expected {num_frames}; bad {bad[:5]}")
    return clip["video_id"], clip["label_index"], num_frames


def make_split(cfg, source_dir, groundtruth, same_footage, old_splits_dir, old_frames_dir,
               clips_dir, workers, dry_run=False):
    """Make the split (see the module docstring).

    Args:
        cfg (dict): Config (splits_dir, frames_dir, classes, split_shares, seed,
            frames_per_video, frame_short_side).
        source_dir (Path): Folder with the long videos.
        groundtruth (Path): groundtruth.json.
        same_footage (Path): CSV with the pairs of videos that show the same footage.
        old_splits_dir (Path): CSVs of the clips whose frames exist already.
        old_frames_dir (Path): Their frames.
        clips_dir (Path): Folder for the new .mp4 clips.
        workers (int): Videos processed at the same time.
        dry_run (bool): Only print the plan. Default False.

    Returns:
        None

    Raises:
        FileExistsError: If the split exists already.
        RuntimeError: If clips could not be cut or frames are missing.
        ValueError: If the result breaks the rules of the split.
    """
    splits_dir, frames_dir = Path(cfg["splits_dir"]), Path(cfg["frames_dir"])
    if any(splits_dir.glob("*.csv")):
        raise FileExistsError(f"{splits_dir} holds a split already. It has to stay fixed, or "
                              "models can't be compared; use another splits_dir for a new one")
    if frames_dir.resolve() == old_frames_dir.resolve():
        raise ValueError("frames_dir must not be the frames folder of the old split")
    if len(cfg["split_shares"]) != len(SPLIT_NAMES):
        raise ValueError(f"split_shares must give the shares of {SPLIT_NAMES}")

    plan = plan_clips(source_dir, groundtruth, cfg["classes"], workers)
    counts = {}
    for clip in plan:
        counts.setdefault(source_video(clip["name"]), [0, 0])[clip["label_index"]] += 1
    assignment = assign_groups(counts, read_same_footage(same_footage),
                               dict(zip(SPLIT_NAMES, cfg["split_shares"])), cfg["seed"])
    for clip in plan:
        name = assignment[source_video(clip["name"])]
        clip["video_id"] = f"{name}/{clip['label']}/{clip['name']}"
        clip["out_path"] = clips_dir / f"{clip['video_id']}.mp4"
    existing = read_existing(old_splits_dir, plan)
    new = [clip for clip in plan if clip["name"] not in existing]
    for name in SPLIT_NAMES:
        videos = [v for v, where in assignment.items() if where == name]
        clips = [sum(counts[v][label] for v in videos) for label in (0, 1)]
        print(f"{name:<6} {len(videos):>4} videos  {sum(clips):>6} clips "
              f"({sum(clips) / len(plan):.2%})  " + ", ".join(
                  f"{c} {n} ({n / sum(clips):.2%})" for c, n in zip(cfg["classes"], clips)))
    print(f"total  {len(counts):>4} videos  {len(plan):>6} clips, {len(new)} of them to be cut")
    if dry_run:
        print("dry run: nothing written")
        return

    problems = make_clips.cut_all_clips(new, make_clips.CLIP_SECONDS, workers)
    if problems:
        raise RuntimeError(f"{len(problems)} clips could not be cut, e.g. {problems[:3]}")

    for name in SPLIT_NAMES:
        for label in cfg["classes"]:
            (frames_dir / name / label).mkdir(parents=True, exist_ok=True)

    def add(clip):
        return add_frames(clip, existing, old_frames_dir, frames_dir, cfg)

    print("extracting the frames of the new clips")
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(add, new))
    print("linking and checking the existing frames")
    with ThreadPoolExecutor(IO_THREADS) as pool:
        rows += list(pool.map(add, [clip for clip in plan if clip["name"] in existing]))

    splits_dir.mkdir(parents=True, exist_ok=True)
    with open(splits_dir / "videos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_video", "set", *cfg["classes"]])
        writer.writerows([v, assignment[v], *counts[v]] for v in sorted(counts))
    shutil.copyfile(same_footage, splits_dir / SAME_FOOTAGE_NAME)
    for name in SPLIT_NAMES:
        write_split_csv(splits_dir / f"{name}.csv",
                        sorted(row for row in rows if row[0].startswith(f"{name}/")))
    print(check_split(splits_dir, cfg["split_shares"]))
    print(f"done: {splits_dir}")


def _self_test():
    """Check the assignment of the videos on made-up clip counts.

    Returns:
        None
    """
    rng = random.Random(1)
    counts = {f"v{i:03d}": [rng.randint(0, 12), rng.randint(0, 9)] for i in range(300)}
    counts.update({"long0": [150, 20], "long1": [90, 3], "long2": [0, 80]})
    shares = {"train": 0.6, "val": 0.2, "test": 0.2}
    assignment = assign_videos(counts, shares, seed=0)
    assert set(assignment) == set(counts), "a video was lost"
    for label in (0, 1):
        total = sum(c[label] for c in counts.values())
        for name, share in shares.items():
            got = sum(counts[v][label] for v, where in assignment.items() if where == name) / total
            assert abs(got - share) < 0.005, f"{name}, class {label}: {got:.3f}, want {share}"
    print("[1] every set gets its share of both classes ... OK")

    shuffled = dict(sorted(counts.items(), key=lambda item: rng.random()))
    assert assign_videos(shuffled, shares, seed=0) == assignment, "depends on the input order"
    print("[2] same seed, same split ... OK")

    pairs = [("v001", "v002"), ("v002", "v003"), ("long0", "long2")]
    grouped = assign_groups(counts, pairs, shares, seed=0)
    assert all(grouped[a] == grouped[b] for a, b in pairs), "same footage in different sets"
    for label in (0, 1):
        total = sum(c[label] for c in counts.values())
        for name, share in shares.items():
            got = sum(counts[v][label] for v, where in grouped.items() if where == name) / total
            assert abs(got - share) < 0.005, f"{name}, class {label}: {got:.3f}, want {share}"
    print("[3] videos with the same footage stay together ... OK")
    print("All 3 checks passed.")


def main():
    """Parse the command line and make the split (or run the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Make the 60/20/20 split from all clips")
    parser.add_argument("--config", default="config_rose.yaml", help="path to the config")
    parser.add_argument("--source", default="ROSE_mpeg", help="folder with the long videos")
    parser.add_argument("--groundtruth", default="groundtruth.json", help="annotation file")
    parser.add_argument("--same-footage", default="same_footage.csv",
                        help="pairs of long videos that show the same footage")
    parser.add_argument("--old-splits", default="data/rose_splits", help="CSVs of existing clips")
    parser.add_argument("--old-frames", default="data/rose_frames", help="their frames")
    parser.add_argument("--clips-dir", default="data/rose_clips_602020", help="for new clips")
    parser.add_argument("--workers", type=int, default=4, help="videos processed at a time")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        make_split(load_config(args.config), Path(args.source), Path(args.groundtruth),
                   Path(args.same_footage), Path(args.old_splits), Path(args.old_frames),
                   Path(args.clips_dir), args.workers, args.dry_run)


if __name__ == "__main__":
    main()
