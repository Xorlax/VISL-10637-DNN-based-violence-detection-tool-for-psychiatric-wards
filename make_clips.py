"""
Cut long, temporally annotated videos (e.g. ROSE) into fixed-length clips labeled
Fight / NonFight, so the clip classifier in this project can be trained on them.

Why this script exists
----------------------
The model in this project gives ONE label per clip (Fight or NonFight). The ROSE videos
are long (5 s to 12 min) and each one contains fights only at some moments, listed in
groundtruth.json as [start, end] time segments in seconds. This script turns every long
video into many short clips (default 5 s) and gives each clip a single label, based on how
much of the clip falls inside an annotated fight.

What it does, step by step
--------------------------
1. CHECK every source video with ffprobe: can it be opened, does it have a video stream,
   and do its duration and frame rate agree with groundtruth.json? Problems are reported.
2. PLAN the clips (pure arithmetic, no video is touched yet): slide a window of
   CLIP_SECONDS over each video, and label every window position:
       fight covers >= FIGHT_MIN_FRACTION of the window          -> Fight
       no fight within NONFIGHT_MARGIN_SECONDS of the window     -> NonFight
       anything in between                                       -> dropped (ambiguous)
   Fights too short to ever fill FIGHT_MIN_FRACTION of a window get one extra window
   centered on them (CENTER_SHORT_FIGHTS).
3. CUT + CONVERT: every source video is decoded ONCE, frame by frame, with OpenCV; the
   frames of each planned clip are piped into ffmpeg, which encodes them as H.264 .mp4
   (see "MPEG input" below). Every clip is then checked for the expected frame count.
4. Write a manifest CSV listing every clip with its source video, times and label.

Output layout (= layout A of prepare_data.py, so it works without changes there):
    OUTPUT_DIR/train/Fight/<clip>.mp4      OUTPUT_DIR/train/NonFight/<clip>.mp4
    OUTPUT_DIR/val/Fight/...               OUTPUT_DIR/val/NonFight/...
    OUTPUT_DIR/test/Fight/...              OUTPUT_DIR/test/NonFight/...
    OUTPUT_DIR/clips_manifest.csv
Clip names are <source video>_t<start time in milliseconds>.mp4, e.g.
fight_0002_t0007500.mp4 = fight_0002.mpeg from 7.500 s to 12.500 s.

The split of every clip comes from the "subset" field of groundtruth.json
(training -> train, validation -> val, testing -> test). All clips of one source video
therefore land in the same split, so no video is seen in both training and testing.

MPEG input (and why the clips are not cut with a plain "ffmpeg -ss")
--------------------------------------------------------------------
The ROSE files are MPEG program streams (.mpeg, codec mpeg1video). They are checked
(step 1) and every clip is CONVERTED to H.264 .mp4 (step 3). Things that matter:
  * Time -> frame: in groundtruth.json, nb_frames = duration * frame_rate, i.e. time t
    means "frame number round(t * fps), counting decoded frames from the first one".
    This script uses exactly that rule, and decodes with OpenCV, the same reader that
    prepare_data.py and infer.py use, so a clip starts at precisely the annotated frame.
  * Seeking with ffmpeg was tested on these files and is NOT exact: "-ss" before "-i"
    loses the first ~0.3 s of the clip, and the usual fast+exact combination starts
    ~0.5 s too early, because the files start at a time offset of 0.53 s. Reading the
    video once from the start avoids seeking altogether (and decodes each video only once,
    instead of once per clip).
  * Copying the MPEG-1 stream without re-encoding ("-c copy") could only cut at key
    frames, so the clips are re-encoded; H.264 .mp4 is also readable everywhere.
  * These files report two frame rates (e.g. r_frame_rate=60, avg_frame_rate=30). The
    real one is the average rate; it is read with ffprobe and written into the clips.

Usage
-----
    python make_clips.py                                  (uses the variables below)
    python make_clips.py --source ROSE_mpeg_100 --output data/rose_clips
    python make_clips.py --dry-run                        (check + plan only, cut nothing)
    python make_clips.py --self-test                      (tiny synthetic test, no data needed)

Then point config.yaml at the clips (raw_dir: <OUTPUT_DIR>) and run prepare_data.py.
Requires ffmpeg and ffprobe on the PATH (with the libx264 encoder).
"""

import argparse
import csv
import json
import random
import shutil
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2  # type: ignore[import-not-found,import-untyped]


# =============================================================================
# SETTINGS - edit these, or override the first ones from the command line
# =============================================================================

# Folder holding the original, long videos (e.g. fight_0001.mpeg ...).
SOURCE_DIR = "ROSE_mpeg_100"

# Folder the short clips are written to. Created if it doesn't exist.
OUTPUT_DIR = "data/rose_clips"

# The annotation file (ActivityNet-style JSON: database -> video name -> annotations).
GROUNDTRUTH_JSON = "groundtruth.json"

# Length of every clip, in seconds. 5 s matches RWF-2000 and config.yaml's infer_clip_seconds.
CLIP_SECONDS = 2.5

# Distance between the start times of two neighbouring windows, in seconds.
# TRAIN: smaller than CLIP_SECONDS -> windows overlap -> more (partly repeated) training clips.
# EVAL (val + test): equal to CLIP_SECONDS -> windows don't overlap -> every moment of the
# video is scored once, so the val/test numbers are not inflated by near-duplicate clips.
TRAIN_STRIDE_SECONDS = 2.5
EVAL_STRIDE_SECONDS = 2.5

# A window is labeled Fight when at least this fraction of it is inside a fight.
FIGHT_MIN_FRACTION = 0.5

# A window is labeled NonFight only if it is at least this many seconds away from every fight.
# Annotators rarely mark the exact frame a fight starts / ends, so this margin keeps
# "almost fight" moments out of the NonFight class. 0 = only require zero overlap.
NONFIGHT_MARGIN_SECONDS = 1.0

# Fights shorter than CLIP_SECONDS * FIGHT_MIN_FRACTION (2.5 s by default) can never fill
# half of a window, so the sliding window alone would never label them Fight.
# True = add one window centered on each such fight, labeled Fight.
CENTER_SHORT_FIGHTS = True
# ...but only for fights at least this long; shorter ones are too brief to be meaningful.
MIN_SHORT_FIGHT_SECONDS = 1.0

# The TRAIN split is shaped in two steps; val / test are never touched, so they reflect
# the real data and cover every moment of every video.
#
# Step 1 - limit on the clips taken from ONE train video, so a few long videos (up to
# ~12 min) don't dominate training with hundreds of near-identical clips.
#   "median" = floor(median video duration / CLIP_SECONDS), computed over ALL videos being
#              processed (every split): the number of clips a median-length video holds.
#              For ROSE_mpeg (median 44.4 s) and 2.5 s clips this is 17.
#   an int   = that many clips.      None = no limit.
# When a video has more clips than the limit, the places are split half / half between
# the classes (NonFight gets floor(limit / 2), Fight the rest); a class with fewer clips
# than its half gives its unused places to the other class. Within a class, the kept
# clips are spread evenly over the video (neighbouring near-duplicates are skipped).
MAX_CLIPS_PER_VIDEO_TRAIN = "median"
#
# Step 2 - balance the train classes to exactly 1 : 1 by removing clips of the larger
# class. Clips are removed from the videos that have the MOST clips of that class first
# (every video is cut down to the same per-video number, "water-filling"), so videos
# with few clips keep all of them; within a video the kept clips stay spread evenly.
# The last few, to hit 1 : 1 exactly, are taken at random (seeded with SEED).
# False = keep the class ratio that step 1 gives.
BALANCE_TRAIN_CLASSES = True
SEED = 0

# Class folder names; must match `classes` in config.yaml.
FIGHT_CLASS = "Fight"
NONFIGHT_CLASS = "NonFight"

# groundtruth.json "subset" value -> output split folder name (as prepare_data.py expects).
SUBSET_TO_SPLIT = {"training": "train", "validation": "val", "testing": "test"}

# Source video file types that are looked for in SOURCE_DIR.
VIDEO_EXTENSIONS = {".mpeg", ".mpg", ".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Video encoding of the output clips:
# CRF 18 = visually near-lossless (lower = better quality and bigger files; 23 is x264's default).
# "veryfast" preset = quick encoding at the cost of slightly bigger files.
X264_CRF = 18
X264_PRESET = "veryfast"

# Number of source videos processed at the same time (each one uses OpenCV + ffmpeg).
WORKERS = 4

# A clip is reported if its frame count differs from CLIP_SECONDS * fps by more than this.
FRAME_COUNT_TOLERANCE = 2

# A source video is reported if its real duration differs from groundtruth.json by more
# than this many seconds, or its frame rate by more than FPS_TOLERANCE.
DURATION_TOLERANCE_SECONDS = 1.0
FPS_TOLERANCE = 0.1

# Small number used when comparing floating-point times (avoids 4.9999999 < 5.0 surprises).
EPS = 1e-6

MANIFEST_NAME = "clips_manifest.csv"
MANIFEST_HEADER = ("split", "label", "clip", "source_video", "start_s", "end_s",
                   "fight_fraction", "reason")


# =============================================================================
# Step 1: check the source videos with ffprobe
# =============================================================================

def probe_video(path):
    """Read the basic properties of a video file with ffprobe.

    Args:
        path (Path): Video file.

    Returns:
        dict with keys:
            codec (str): Video codec name, e.g. "mpeg1video".
            width, height (int): Frame size in pixels.
            fps (float): Average frame rate (the real one; see "MPEG input" above).
            fps_str (str): The same rate as ffmpeg's exact fraction, e.g. "24000/1001".
            duration (float): Duration in seconds.

    Raises:
        RuntimeError: If ffprobe fails (unreadable file) or finds no video stream.
    """
    # Ask ffprobe for the container duration and for the properties of every stream, as JSON.
    cmd = ["ffprobe", "-v", "error", "-of", "json",
           "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate",
           str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe cannot read {path}: {result.stderr.strip()}")
    info = json.loads(result.stdout)

    # Keep the first video stream (ROSE files also have an audio stream, which is ignored).
    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"{path} has no video stream")
    stream = video_streams[0]

    # avg_frame_rate is a fraction string like "30/1" or "24000/1001".
    fps_str = stream.get("avg_frame_rate", "0/0")
    num, den = (int(x) for x in fps_str.split("/"))
    fps = num / den if den else 0.0
    if fps <= 0:
        raise RuntimeError(f"{path}: ffprobe reports no frame rate ({fps_str})")

    return {"codec": stream.get("codec_name", "?"),
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
            "fps": fps,
            "fps_str": fps_str,
            "duration": float(info["format"]["duration"])}


def check_sources(source_dir, database):
    """Match the source videos with groundtruth.json and check each one with ffprobe.

    Videos without an annotation entry, unreadable videos and videos whose subset isn't in
    SUBSET_TO_SPLIT are skipped (with a printed note). A duration or frame-rate mismatch
    with groundtruth.json is only reported, because the annotation times may still be fine.

    Args:
        source_dir (Path): Folder with the long videos.
        database (dict): The "database" part of groundtruth.json (video name -> entry).

    Returns:
        list of dict: One per usable video: {"name", "path", "probe" (from probe_video),
            "entry" (its groundtruth.json entry), "split"}, sorted by name.

    Raises:
        FileNotFoundError: If source_dir doesn't exist or holds no videos.
    """
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source folder not found: {source_dir}")
    paths = sorted(p for p in source_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"no videos with extensions {sorted(VIDEO_EXTENSIONS)} in {source_dir}")

    videos, codecs = [], {}
    for path in paths:
        name = path.stem   # "fight_0001.mpeg" -> "fight_0001", the key used in groundtruth.json

        entry = database.get(name)
        if entry is None:
            print(f"  skip {path.name}: no entry in the groundtruth file")
            continue
        split = SUBSET_TO_SPLIT.get(entry.get("subset"))
        if split is None:
            print(f"  skip {path.name}: subset '{entry.get('subset')}' is not in {list(SUBSET_TO_SPLIT)}")
            continue
        try:
            probe = probe_video(path)
        except RuntimeError as err:
            print(f"  skip {path.name}: {err}")
            continue

        # Compare the real file with what the annotation file says about it.
        json_duration, json_fps = entry.get("duration"), entry.get("frame_rate")
        if json_duration is not None and abs(probe["duration"] - json_duration) > DURATION_TOLERANCE_SECONDS:
            print(f"  warning {path.name}: file lasts {probe['duration']:.2f} s, "
                  f"groundtruth says {json_duration:.2f} s")
        if json_fps is not None and abs(probe["fps"] - json_fps) > FPS_TOLERANCE:
            print(f"  warning {path.name}: file has {probe['fps']:.3f} fps, groundtruth says {json_fps:.3f}")

        codecs[probe["codec"]] = codecs.get(probe["codec"], 0) + 1
        videos.append({"name": name, "path": path, "probe": probe, "entry": entry, "split": split})

    print(f"  {len(videos)} of {len(paths)} videos usable; codecs: {codecs}")
    return videos


# =============================================================================
# Step 2: plan the clips (pure arithmetic on the annotation times)
# =============================================================================

def merge_segments(segments):
    """Merge overlapping or touching [start, end] segments into disjoint ones.

    Example: [[1, 3], [2, 5], [7, 8]] -> [(1, 5), (7, 8)].
    Needed so that two overlapping annotations aren't counted twice in fight_overlap().

    Args:
        segments (list of [float, float]): Time segments in seconds, in any order.

    Returns:
        list of (float, float): Sorted, non-overlapping segments.
    """
    merged = []
    for start, end in sorted(segments):
        if merged and start <= merged[-1][1]:         # overlaps / touches the previous one
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def fight_overlap(start, end, fights):
    """Seconds of the window [start, end] that lie inside a fight.

    Args:
        start, end (float): Window, in seconds.
        fights (list of (float, float)): Disjoint fight segments (from merge_segments).

    Returns:
        float: Overlap in seconds (0 .. end - start).
    """
    # For each fight, the overlap is the length of the intersection of the two intervals.
    return sum(max(0.0, min(end, f_end) - max(start, f_start)) for f_start, f_end in fights)


def distance_to_fight(start, end, fights):
    """Shortest gap in seconds between the window [start, end] and any fight (0 if they overlap).

    Args:
        start, end (float): Window, in seconds.
        fights (list of (float, float)): Fight segments.

    Returns:
        float: Gap in seconds; infinity if there are no fights.
    """
    gaps = [max(0.0, f_start - end, start - f_end) for f_start, f_end in fights]
    return min(gaps, default=float("inf"))


def plan_video_clips(duration, fight_segments, clip_seconds, stride, fight_min_fraction,
                     nonfight_margin, center_short_fights, min_short_fight):
    """Decide which windows of one video become clips, and their labels.

    Args:
        duration (float): Usable length of the video, in seconds.
        fight_segments (list of [float, float]): Annotated fights, in seconds.
        clip_seconds (float): Window length.
        stride (float): Distance between window starts.
        fight_min_fraction (float): Minimum fight fraction for a Fight label.
        nonfight_margin (float): Minimum distance to any fight for a NonFight label.
        center_short_fights (bool): Add a centered window for each short fight.
        min_short_fight (float): Fights shorter than this get no centered window.

    Returns:
        list of dict: One per clip, sorted by start time:
            {"start", "end", "label" (FIGHT_CLASS or NONFIGHT_CLASS),
             "fight_fraction" (float), "reason" ("window" or "centered_short_fight")}.
    """
    # Clamp the annotations to the video (they occasionally run a little past its end),
    # then merge overlapping ones.
    fights = merge_segments([(max(0.0, s), min(duration, e)) for s, e in fight_segments
                             if min(duration, e) > max(0.0, s)])
    clips = []
    if duration + EPS < clip_seconds:
        return clips   # the video is shorter than one clip

    # --- 2a) sliding window: starts at 0, stride, 2*stride, ... while the window fits ---
    n_windows = int((duration - clip_seconds + EPS) // stride) + 1
    for i in range(n_windows):
        start = i * stride
        end = start + clip_seconds
        fraction = fight_overlap(start, end, fights) / clip_seconds

        if fraction + EPS >= fight_min_fraction:
            label = FIGHT_CLASS
        elif distance_to_fight(start, end, fights) + EPS >= nonfight_margin and fraction == 0:
            label = NONFIGHT_CLASS
        else:
            continue   # partly fight, or too close to a fight: ambiguous, so not used

        clips.append({"start": start, "end": end, "label": label,
                      "fight_fraction": fraction, "reason": "window"})

    # --- 2b) one centered window per short fight ---
    if center_short_fights:
        short_limit = clip_seconds * fight_min_fraction   # fights shorter than this can't win 2a
        for f_start, f_end in fights:
            length = f_end - f_start
            if not (min_short_fight - EPS <= length < short_limit):
                continue
            # Skip it if a Fight window from 2a already contains the whole fight.
            if any(c["label"] == FIGHT_CLASS and c["start"] <= f_start + EPS and f_end <= c["end"] + EPS
                   for c in clips):
                continue
            # Center the window on the fight, then shift it back inside the video if needed.
            center = (f_start + f_end) / 2
            start = min(max(0.0, center - clip_seconds / 2), duration - clip_seconds)
            end = start + clip_seconds
            clips.append({"start": start, "end": end, "label": FIGHT_CLASS,
                          "fight_fraction": fight_overlap(start, end, fights) / clip_seconds,
                          "reason": "centered_short_fight"})

    return sorted(clips, key=lambda c: c["start"])


def spread_evenly(items, k):
    """Pick k items spread evenly over a list (the center item of k equal pieces).

    Args:
        items (list): Items in order (e.g. clips sorted by start time).
        k (int): How many to keep.

    Returns:
        list: k items in their original order (all items if len(items) <= k).
    """
    n = len(items)
    if n <= k:
        return list(items)
    return [items[int((i + 0.5) * n / k)] for i in range(k)]


def limit_video_clips(clips, max_clips):
    """Keep at most max_clips clips of one video, split half / half between the classes.

    NonFight gets floor(max_clips / 2) places and Fight the rest; a class with fewer clips
    than its places leaves them to the other class. Within each class the kept clips are
    spread evenly over the video.

    Args:
        clips (list of dict): One video's clips from plan_video_clips(), sorted by start.
        max_clips (int): Most clips to keep.

    Returns:
        list of dict: The kept clips, sorted by start time.
    """
    if len(clips) <= max_clips:
        return clips
    fight = [c for c in clips if c["label"] == FIGHT_CLASS]
    nonfight = [c for c in clips if c["label"] != FIGHT_CLASS]
    n_fight = min(len(fight), max_clips - min(len(nonfight), max_clips // 2))
    n_nonfight = min(len(nonfight), max_clips - n_fight)
    kept = spread_evenly(fight, n_fight) + spread_evenly(nonfight, n_nonfight)
    return sorted(kept, key=lambda c: c["start"])


def resolve_clips_per_video(setting, durations, clip_seconds):
    """Turn the MAX_CLIPS_PER_VIDEO_TRAIN setting into a number of clips (or None).

    Args:
        setting ("median", int or None): See MAX_CLIPS_PER_VIDEO_TRAIN.
        durations (list of float): Duration of every video, in seconds.
        clip_seconds (float): Clip length.

    Returns:
        int or None: The limit; None = no limit.

    Raises:
        ValueError: If the setting is not "median", a positive int or None.
    """
    if setting is None:
        return None
    if setting == "median":
        if not durations:
            return None
        return max(1, int(statistics.median(durations) / clip_seconds + EPS))
    if isinstance(setting, int) and not isinstance(setting, bool) and setting > 0:
        return setting
    raise ValueError(f"MAX_CLIPS_PER_VIDEO_TRAIN must be 'median', a positive int or None, got {setting!r}")


def usable_duration(video):
    """Usable length of a source video: the shorter of the JSON and the ffprobe duration.

    Args:
        video (dict): From check_sources().

    Returns:
        float: Seconds; no window may run past this.
    """
    json_duration = video["entry"].get("duration", video["probe"]["duration"])
    return min(video["probe"]["duration"], json_duration)


def plan_all_clips(videos, output_dir, settings):
    """Plan the clips of every video and decide their output paths.

    Args:
        videos (list of dict): From check_sources().
        output_dir (Path): Root output folder.
        settings (dict): The SETTINGS values (see build_settings()).

    Returns:
        list of dict: One per clip: the plan_video_clips() keys plus "split", "video"
            (the source video dict) and "out_path" (Path).
    """
    # Per-video limit for train (see MAX_CLIPS_PER_VIDEO_TRAIN), from ALL videos' durations.
    max_clips = resolve_clips_per_video(settings["max_clips_per_video_train"],
                                        [usable_duration(v) for v in videos],
                                        settings["clip_seconds"])
    if max_clips is not None:
        print(f"  clips per train video: at most {max_clips} "
              f"(setting {settings['max_clips_per_video_train']!r})")
    n_before = n_after = 0

    plan = []
    for video in videos:
        # Use the shorter of the two durations, so no window runs past the real end of the file.
        duration = usable_duration(video)

        # Only "Fight" annotations are used (ROSE has no other label, but be safe).
        fight_segments = [a["segment"] for a in video["entry"].get("annotations", [])
                          if a.get("label") == FIGHT_CLASS]

        # Train: overlapping windows; val / test: non-overlapping ones (see the SETTINGS).
        stride = settings["train_stride"] if video["split"] == "train" else settings["eval_stride"]

        clips = plan_video_clips(duration, fight_segments, settings["clip_seconds"], stride,
                                 settings["fight_min_fraction"], settings["nonfight_margin"],
                                 settings["center_short_fights"], settings["min_short_fight"])
        if max_clips is not None and video["split"] == "train":
            n_before += len(clips)
            clips = limit_video_clips(clips, max_clips)
            n_after += len(clips)
        for clip in clips:
            # e.g. data/rose_clips/train/Fight/fight_0003_t0050500.mp4
            name = f"{video['name']}_t{round(clip['start'] * 1000):07d}.mp4"
            clip.update(split=video["split"], video=video,
                        out_path=output_dir / video["split"] / clip["label"] / name)
            plan.append(clip)
    if max_clips is not None:
        print(f"  per-video limit: kept {n_after} of {n_before} train clips")

    # Step 2: balance the train classes to 1 : 1 (see BALANCE_TRAIN_CLASSES).
    if settings["balance_train_classes"]:
        plan = balance_classes(plan, "train", settings["seed"])
    return plan


def balance_classes(plan, split, seed):
    """Remove clips of the larger class of one split until both classes have the same count.

    "Water-filling": find the per-video level c such that keeping at most c clips of the
    larger class per video leaves just enough of them; videos above c are cut to c (kept
    clips spread evenly), and a few seeded-random videos at c lose one more, to land
    exactly on the smaller class's count.

    Args:
        plan (list of dict): Clips with "split", "label", "start" and "video" (dict with "name").
        split (str): The split to balance; other splits are returned unchanged.
        seed (int): Seed for choosing the videos that lose the last few clips.

    Returns:
        list of dict: The plan without the removed clips, in the original order.
    """
    by_label = {FIGHT_CLASS: [], NONFIGHT_CLASS: []}
    for c in plan:
        if c["split"] == split:
            by_label[c["label"]].append(c)
    big, small = sorted(by_label, key=lambda k: len(by_label[k]), reverse=True)
    target = len(by_label[small])
    if len(by_label[big]) == target:
        return plan

    per_video = {}   # video name -> that video's clips of the larger class, by start time
    for c in sorted(by_label[big], key=lambda c: (c["video"]["name"], c["start"])):
        per_video.setdefault(c["video"]["name"], []).append(c)
    counts = {name: len(clips) for name, clips in per_video.items()}

    level = 0        # lowest level that keeps at least `target` clips
    while sum(min(k, level) for k in counts.values()) < target:
        level += 1
    keep = {name: min(k, level) for name, k in counts.items()}
    extra = sum(keep.values()) - target
    at_level = sorted(name for name, k in keep.items() if k == level)   # always > extra of them
    for name in random.Random(seed).sample(at_level, extra):
        keep[name] -= 1

    kept_ids = {id(c) for name, clips in per_video.items()
                for c in spread_evenly(clips, keep[name])}
    removed = {id(c) for c in by_label[big]} - kept_ids
    print(f"  balancing {split}: kept {target} of {len(by_label[big])} {big} clips "
          f"(at most {level} per video), {target} {small} -> 1 : 1")
    return [c for c in plan if id(c) not in removed]


def print_plan_summary(plan):
    """Print a table: number of clips (and total minutes) per split and label.

    Args:
        plan (list of dict): From plan_all_clips().

    Returns:
        None
    """
    print(f"  {'split':<6} {FIGHT_CLASS:>10} {NONFIGHT_CLASS:>10}   (clips)")
    for split in ("train", "val", "test"):
        counts = [sum(1 for c in plan if c["split"] == split and c["label"] == label)
                  for label in (FIGHT_CLASS, NONFIGHT_CLASS)]
        print(f"  {split:<6} {counts[0]:>10} {counts[1]:>10}")
    n_centered = sum(1 for c in plan if c["reason"] == "centered_short_fight")
    print(f"  total {len(plan)} clips, of which {n_centered} centered on short fights")


# =============================================================================
# Step 3: cut + convert the clips (OpenCV decodes, ffmpeg encodes)
# =============================================================================

def count_frames(path):
    """Number of video frames in a file (counted by reading the packets, which is fast).

    Args:
        path (Path): Video file.

    Returns:
        int: Frame count, or -1 if ffprobe fails.
    """
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
           "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return int(result.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def start_encoder(out_path, width, height, fps_str):
    """Start an ffmpeg process that turns raw frames sent to its stdin into an H.264 .mp4.

    Args:
        out_path (Path): File ffmpeg writes to.
        width, height (int): Size of the frames that will be sent.
        fps_str (str): Frame rate written into the file, e.g. "30/1" or "24000/1001".

    Returns:
        subprocess.Popen: The running ffmpeg; write frames to .stdin, then close it.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        # INPUT = raw, uncompressed frames arriving through a pipe, exactly as OpenCV gives them:
        # 8-bit BGR pixels, width x height, at the source frame rate.
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", fps_str,
        "-i", "-",                             # "-" = read the input from stdin
        # libx264 needs an even width and height; round odd sizes down by one pixel.
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        # OUTPUT = H.264 video in an .mp4 file, no audio.
        "-c:v", "libx264", "-preset", X264_PRESET, "-crf", str(X264_CRF),
        "-pix_fmt", "yuv420p",                 # the most widely readable pixel format
        "-movflags", "+faststart",             # put the index at the file start (faster to open)
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def finish_encoder(clip, proc, expected_frames):
    """Close one clip's ffmpeg, move the file to its final name and check its frame count.

    Args:
        clip (dict): Plan entry (needs "out_path" and "tmp_path").
        proc (subprocess.Popen): Its ffmpeg process (from start_encoder).
        expected_frames (int): Frames the clip should hold.

    Returns:
        str or None: A problem message, or None if all is well.
    """
    try:
        proc.stdin.close()                     # end of input -> ffmpeg finishes the file
    except BrokenPipeError:
        pass                                   # ffmpeg already died; its error is read below
    err = proc.stderr.read().decode(errors="replace").strip()
    if proc.wait() != 0:
        clip["tmp_path"].unlink(missing_ok=True)
        return f"ffmpeg failed on {clip['out_path'].name}: {err}"
    # The clip was written under a temporary name and only now gets its real name, so an
    # interrupted run never leaves a half-written file that a re-run would mistake for done.
    clip["tmp_path"].replace(clip["out_path"])
    frames = count_frames(clip["out_path"])
    if abs(frames - expected_frames) > FRAME_COUNT_TOLERANCE:
        return f"{clip['out_path'].name}: {frames} frames, expected {expected_frames}"
    return None


def cut_video_clips(video, clips, clip_seconds):
    """Write all the planned clips of ONE source video, decoding the video only once.

    How it works: the video is read from the first frame to the last frame any clip needs.
    Frame number i (counting from 0) belongs to the clip if
        first_frame <= i < first_frame + frames_per_clip,   with
        first_frame = round(start_seconds * fps),  frames_per_clip = round(clip_seconds * fps).
    Each clip has its own ffmpeg process; when the reader reaches a clip's first frame, that
    process is started, and each frame is sent to every clip that is "open" at that moment
    (with overlapping windows, one frame can belong to two clips). When a clip has all its
    frames, its ffmpeg is closed. Frames no clip needs are skipped without being converted
    to an image (cap.grab()), which is faster.

    Args:
        video (dict): Source video, from check_sources().
        clips (list of dict): Its planned clips that don't exist yet.
        clip_seconds (float): Clip length.

    Returns:
        list of str: Problems (empty if everything went well).
    """
    fps = video["probe"]["fps"]
    frames_per_clip = round(clip_seconds * fps)          # e.g. 5 s * 30 fps = 150 frames
    for clip in clips:
        clip["first_frame"] = round(clip["start"] * fps)  # e.g. 7.5 s * 30 fps = frame 225
        clip["tmp_path"] = clip["out_path"].with_name(clip["out_path"].stem + ".part.mp4")
        clip["out_path"].parent.mkdir(parents=True, exist_ok=True)
    waiting = sorted(clips, key=lambda c: c["first_frame"])   # clips not started yet
    last_needed = max(c["first_frame"] for c in clips) + frames_per_clip

    problems = []
    open_clips = []        # clips being written: [clip, ffmpeg process, frames sent so far]
    cap = cv2.VideoCapture(str(video["path"]))
    try:
        for index in range(last_needed):                  # index = frame number in the video
            starts_here = bool(waiting) and waiting[0]["first_frame"] <= index
            if not open_clips and not starts_here:
                if not cap.grab():                        # nobody needs this frame: skip it
                    break
                continue
            ok, frame = cap.read()                        # frame: (H, W, 3), uint8, BGR
            if not ok:
                break

            # start the ffmpeg of every clip that begins at this frame
            while waiting and waiting[0]["first_frame"] <= index:
                clip = waiting.pop(0)
                height, width = frame.shape[:2]
                open_clips.append([clip, start_encoder(clip["tmp_path"], width, height,
                                                       video["probe"]["fps_str"]), 0])

            # send the frame to every open clip; close the ones that are complete
            data = frame.tobytes()
            for entry in list(open_clips):
                clip, proc, sent = entry
                try:
                    proc.stdin.write(data)
                except BrokenPipeError:                   # ffmpeg died: report and drop it
                    problems.append(finish_encoder(clip, proc, frames_per_clip))
                    open_clips.remove(entry)
                    continue
                entry[2] = sent + 1
                if entry[2] == frames_per_clip:
                    problem = finish_encoder(clip, proc, frames_per_clip)
                    if problem:
                        problems.append(problem)
                    open_clips.remove(entry)
    finally:
        cap.release()
        # Clips still open here did not get all their frames (the video ended early, or an
        # error / Ctrl+C interrupted the loop): stop their ffmpeg and delete the partial file.
        for clip, proc, sent in open_clips:
            proc.kill()
            proc.wait()
            clip["tmp_path"].unlink(missing_ok=True)
            problems.append(f"{clip['out_path'].name}: video ended after {sent} of "
                            f"{frames_per_clip} frames; clip not written")
        for clip in waiting:
            problems.append(f"{clip['out_path'].name}: video ended before frame "
                            f"{clip['first_frame']}; clip not written")
    return [p for p in problems if p]


def cut_all_clips(plan, clip_seconds, workers):
    """Cut every planned clip that doesn't exist yet; `workers` source videos at a time.

    Existing clips are skipped, so an interrupted run can simply be started again.

    Args:
        plan (list of dict): From plan_all_clips().
        clip_seconds (float): Clip length.
        workers (int): Number of source videos processed in parallel.

    Returns:
        list of str: Problems (empty if everything went well).
    """
    # Group the clips that still have to be made by their source video.
    todo = {}
    for clip in plan:
        if not clip["out_path"].exists():
            todo.setdefault(clip["video"]["name"], []).append(clip)
    n_todo = sum(len(c) for c in todo.values())
    print(f"  {len(plan) - n_todo} clips already exist, {n_todo} to cut from {len(todo)} videos")

    problems = []
    # Threads are enough: OpenCV decoding and the ffmpeg processes do the heavy work
    # outside Python's global lock.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(cut_video_clips, clips[0]["video"], clips, clip_seconds): name
                   for name, clips in todo.items()}
        for done, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            video_problems = future.result()
            problems += video_problems
            print(f"  [{done}/{len(todo)}] {name}: {len(todo[name])} clips"
                  + (f", {len(video_problems)} problems" if video_problems else ""))
    return problems


# =============================================================================
# Step 4: manifest + leftovers check
# =============================================================================

def write_manifest(plan, output_dir):
    """Write OUTPUT_DIR/clips_manifest.csv: one row per clip (what came from where).

    Args:
        plan (list of dict): From plan_all_clips().
        output_dir (Path): Root output folder.

    Returns:
        Path: The manifest file.
    """
    path = output_dir / MANIFEST_NAME
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_HEADER)
        for c in plan:
            writer.writerow([c["split"], c["label"], c["out_path"].relative_to(output_dir).as_posix(),
                             c["video"]["path"].name, f"{c['start']:.3f}", f"{c['end']:.3f}",
                             f"{c['fight_fraction']:.3f}", c["reason"]])
    return path


def find_stale_clips(plan, output_dir):
    """List .mp4 files in OUTPUT_DIR that are not part of the current plan.

    They appear when the settings are changed and the script is run again on the same
    output folder; prepare_data.py would still use them, so they are reported.

    Args:
        plan (list of dict): From plan_all_clips().
        output_dir (Path): Root output folder.

    Returns:
        list of Path: Clips on disk that the current settings did not plan.
    """
    planned = {c["out_path"].resolve() for c in plan}
    return sorted(p for p in output_dir.rglob("*.mp4") if p.resolve() not in planned)


# =============================================================================
# Main flow
# =============================================================================

def build_settings(**overrides):
    """Collect the SETTINGS values into one dict, with optional overrides (used by the self-test).

    Args:
        **overrides: Any key of the returned dict.

    Returns:
        dict: All settings used by run().
    """
    settings = {
        "source_dir": SOURCE_DIR, "output_dir": OUTPUT_DIR, "groundtruth": GROUNDTRUTH_JSON,
        "clip_seconds": CLIP_SECONDS, "train_stride": TRAIN_STRIDE_SECONDS,
        "eval_stride": EVAL_STRIDE_SECONDS, "fight_min_fraction": FIGHT_MIN_FRACTION,
        "nonfight_margin": NONFIGHT_MARGIN_SECONDS, "center_short_fights": CENTER_SHORT_FIGHTS,
        "min_short_fight": MIN_SHORT_FIGHT_SECONDS,
        "max_clips_per_video_train": MAX_CLIPS_PER_VIDEO_TRAIN,
        "balance_train_classes": BALANCE_TRAIN_CLASSES, "seed": SEED,
        "workers": WORKERS,
    }
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}")
    settings.update(overrides)
    return settings


def run(settings, dry_run=False):
    """Check, plan, cut and write the manifest (the 4 steps in the module docstring).

    Args:
        settings (dict): From build_settings().
        dry_run (bool): True = stop after printing the plan; nothing is written.

    Returns:
        list of dict: The plan (one entry per clip).

    Raises:
        FileNotFoundError: If ffmpeg / ffprobe, the source folder or the groundtruth file is missing.
    """
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FileNotFoundError(f"'{tool}' is not on the PATH; install ffmpeg first")

    source_dir, output_dir = Path(settings["source_dir"]), Path(settings["output_dir"])
    with open(settings["groundtruth"], "r", encoding="utf-8") as f:
        database = json.load(f)["database"]

    print(f"[1/4] checking videos in {source_dir}")
    videos = check_sources(source_dir, database)

    print(f"[2/4] planning {settings['clip_seconds']:g} s clips")
    plan = plan_all_clips(videos, output_dir, settings)
    print_plan_summary(plan)
    if dry_run:
        print("dry run: nothing written")
        return plan

    print(f"[3/4] cutting clips into {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)   # create the output folder if needed
    # prepare_data.py needs both class folders in every split, even if one ends up empty.
    for split in sorted({v["split"] for v in videos}):
        for label in (FIGHT_CLASS, NONFIGHT_CLASS):
            (output_dir / split / label).mkdir(parents=True, exist_ok=True)
    problems = cut_all_clips(plan, settings["clip_seconds"], settings["workers"])

    print("[4/4] writing manifest")
    print(f"  {write_manifest(plan, output_dir)}")
    stale = find_stale_clips(plan, output_dir)
    if stale:
        problems.append(f"{len(stale)} clips in {output_dir} are not from the current settings "
                        f"(e.g. {stale[0]}); delete them or use a new output folder")
    for p in problems:
        print(f"  PROBLEM: {p}")
    print("done" + (f" with {len(problems)} problems" if problems else ", no problems"))
    return plan


# =============================================================================
# Self-test:  python make_clips.py --self-test
# =============================================================================

def _self_test():
    """Check the labeling rules and a real ffmpeg cut on two tiny synthetic MPEG videos.

    Returns:
        None
    """
    # 1) helpers
    assert merge_segments([[7, 8], [1, 3], [2, 5]]) == [(1, 5), (7, 8)]
    assert fight_overlap(0, 5, [(4, 6)]) == 1
    assert distance_to_fight(0, 5, [(6, 9)]) == 1 and distance_to_fight(0, 5, [(4, 9)]) == 0
    print("[1] interval helpers ... OK")

    # 2) labeling, worked by hand (5 s clips, stride 2.5, fight >= 50 %, margin 1 s):
    #    20 s video, fights 6-12 s and 16-17 s.
    #      0-5     no fight, 1 s from the 6 s fight      -> NonFight
    #      2.5-7.5 30 % fight                            -> dropped
    #      5-10    80 % fight                            -> Fight
    #      7.5-12.5 90 % fight                           -> Fight
    #      10-15, 12.5-17.5, 15-20  20-40 % fight         -> dropped
    #      the 1 s fight at 16-17 s gets a centered window 14-19 s -> Fight
    clips = plan_video_clips(20.0, [[6, 12], [16, 17]], 5.0, 2.5, 0.5, 1.0, True, 1.0)
    got = [(c["start"], c["label"], c["reason"]) for c in clips]
    want = [(0.0, NONFIGHT_CLASS, "window"), (5.0, FIGHT_CLASS, "window"),
            (7.5, FIGHT_CLASS, "window"), (14.0, FIGHT_CLASS, "centered_short_fight")]
    assert got == want, got
    print("[2] window labeling ... OK")

    # 2b) per-video limit: half / half between classes, spread evenly; median rule
    #     fake video: 10 clips at t = 0..9, Fight at 2, 3, 4, 5, 6, 7, NonFight at 0, 1, 8, 9
    fake = [{"start": float(i), "label": FIGHT_CLASS if 2 <= i <= 7 else NONFIGHT_CLASS}
            for i in range(10)]
    starts = lambda clips: [int(c["start"]) for c in clips]
    #   limit 5: NonFight gets 2 (spread over 0,1,8,9 -> 1, 9), Fight 3 (over 2..7 -> 3, 5, 7)
    assert starts(limit_video_clips(fake, 5)) == [1, 3, 5, 7, 9], starts(limit_video_clips(fake, 5))
    #   limit 9: NonFight has only 4 -> all 4, Fight takes the other 5 places
    assert starts(limit_video_clips(fake, 9)).count(0) == 1 and len(limit_video_clips(fake, 9)) == 9
    assert sum(c["label"] == NONFIGHT_CLASS for c in limit_video_clips(fake, 9)) == 4
    assert limit_video_clips(fake, 20) == fake
    assert resolve_clips_per_video("median", [3.2, 44.42, 700.0], 2.5) == 17
    assert resolve_clips_per_video("median", [5.0, 10.0], 2.5) == 3        # 7.5 / 2.5 = 3 exactly
    assert resolve_clips_per_video(None, [44.0], 2.5) is None
    assert resolve_clips_per_video(8, [44.0], 2.5) == 8

    # 2c) balancing: Fight 6 (video a) + 2 (video b) + 1 (video c) = 9, NonFight 5
    #     -> keep 5 Fight; water level 2 gives 2 + 2 + 1 = 5: a is cut to 2, b and c untouched
    mk = lambda v, t, lab, split="train": {"video": {"name": v}, "start": float(t), "label": lab,
                                           "split": split}
    plan = ([mk("a", t, FIGHT_CLASS) for t in range(6)] + [mk("b", t, FIGHT_CLASS) for t in range(2)]
            + [mk("c", 0, FIGHT_CLASS)] + [mk("d", t, NONFIGHT_CLASS) for t in range(5)]
            + [mk("e", t, FIGHT_CLASS, "test") for t in range(4)])
    out = balance_classes(plan, "train", seed=0)
    train = [c for c in out if c["split"] == "train"]
    assert sum(c["label"] == FIGHT_CLASS for c in train) == 5 == sum(c["label"] == NONFIGHT_CLASS for c in train)
    assert starts(c for c in train if c["video"]["name"] == "a") == [1, 4]   # spread over 0..5
    assert sum(c["split"] == "test" for c in out) == 4, "other splits must not change"
    #     exact landing: level 2 would keep 2 + 2 + 1 = 5 > 4 -> one random video at 2 loses one
    plan4 = plan[:9] + [mk("d", t, NONFIGHT_CLASS) for t in range(4)]   # same Fight, 4 NonFight
    out = balance_classes(plan4, "train", seed=0)
    assert sum(c["label"] == FIGHT_CLASS for c in out) == 4 == sum(c["label"] == NONFIGHT_CLASS for c in out)
    print("[2b] clips-per-video limit, [2c] class balancing ... OK")

    # 3) end to end on real MPEG-1 files made by ffmpeg (they get the same start-time
    #    offset as the ROSE files), with the same settings as above.
    if shutil.which("ffmpeg") is None:
        print("[3] skipped: ffmpeg not installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        src.mkdir()
        for name, seconds in (("vid_a", 20), ("vid_b", 12)):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi",
                            "-i", f"testsrc=duration={seconds}:size=161x120:rate=25",   # odd width on purpose
                            "-c:v", "mpeg1video", "-f", "mpeg", str(src / f"{name}.mpeg")], check=True)
        gt = {"database": {
            "vid_a": {"duration": 20.0, "frame_rate": 25.0, "subset": "training",
                      "annotations": [{"segment": [6, 12], "label": "Fight"},
                                      {"segment": [16, 17], "label": "Fight"}]},
            # test split -> stride 5: 0-5 s is 80 % fight -> Fight; 5-10 s is 1 s away -> NonFight
            "vid_b": {"duration": 12.0, "frame_rate": 25.0, "subset": "testing",
                      "annotations": [{"segment": [0, 4], "label": "Fight"}]}}}
        (tmp / "gt.json").write_text(json.dumps(gt), encoding="utf-8")

        out = tmp / "new" / "clips"   # does not exist yet: must be created
        # The expected files below are worked out for these values, so they are pinned here
        # instead of read from the SETTINGS (which are meant to be edited).
        settings = build_settings(source_dir=src, output_dir=out, groundtruth=tmp / "gt.json",
                                  workers=2, clip_seconds=5.0, train_stride=2.5, eval_stride=5.0,
                                  fight_min_fraction=0.5, nonfight_margin=1.0,
                                  center_short_fights=True, min_short_fight=1.0,
                                  max_clips_per_video_train=None, balance_train_classes=False)
        plan = run(settings)

        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.mp4"))
        assert files == ["test/Fight/vid_b_t0000000.mp4", "test/NonFight/vid_b_t0005000.mp4",
                         "train/Fight/vid_a_t0005000.mp4", "train/Fight/vid_a_t0007500.mp4",
                         "train/Fight/vid_a_t0014000.mp4", "train/NonFight/vid_a_t0000000.mp4"], files
        for p in out.rglob("*.mp4"):   # 5 s at 25 fps = exactly 125 frames
            assert count_frames(p) == 125, f"{p}: {count_frames(p)} frames"
        with open(out / MANIFEST_NAME, encoding="utf-8") as f:
            assert len(list(csv.reader(f))) == len(plan) + 1, "manifest rows != clips"
        print("[3] cut, frame counts, folders, manifest ... OK")

        # 3b) frame-exact start: the clip starting at 7.5 s must begin with source frame
        #     round(7.5 * 25) = 188 (read the source with OpenCV and find the best match).
        cap = cv2.VideoCapture(str(src / "vid_a.mpeg"))
        source = [cap.read()[1].astype(float) for _ in range(195)][183:194]   # frames 183..193
        cap.release()
        ok, first = cv2.VideoCapture(str(out / "train/Fight/vid_a_t0007500.mp4")).read()
        first = cv2.resize(first, (source[0].shape[1], source[0].shape[0])).astype(float)  # 160 -> 161 px
        best = 183 + min(range(len(source)), key=lambda k: abs(source[k] - first).mean())
        assert ok and best == 188, f"clip starts at source frame {best}, expected 188"
        print("[3b] clip starts at the exact frame ... OK")

        # 4) a second run cuts nothing (resume) and the result is unchanged
        before = {p: p.stat().st_mtime for p in out.rglob("*.mp4")}
        run(settings)
        assert before == {p: p.stat().st_mtime for p in out.rglob("*.mp4")}, "re-run rewrote clips"
        print("[4] re-run skips existing clips ... OK")
    print("All 4 checks passed.")


def main():
    """Parse the command line and run the clip cutting (or the self-test).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Cut annotated long videos into labeled clips")
    parser.add_argument("--source", default=SOURCE_DIR, help=f"folder of long videos (default {SOURCE_DIR})")
    parser.add_argument("--output", default=OUTPUT_DIR, help=f"folder for the clips (default {OUTPUT_DIR})")
    parser.add_argument("--groundtruth", default=GROUNDTRUTH_JSON,
                        help=f"annotation JSON (default {GROUNDTRUTH_JSON})")
    parser.add_argument("--workers", type=int, default=WORKERS, help="source videos processed in parallel")
    parser.add_argument("--dry-run", action="store_true", help="check and plan only, write nothing")
    parser.add_argument("--self-test", action="store_true", help="run the self-test and exit")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    settings = build_settings(source_dir=args.source, output_dir=args.output,
                              groundtruth=args.groundtruth, workers=args.workers)
    run(settings, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
