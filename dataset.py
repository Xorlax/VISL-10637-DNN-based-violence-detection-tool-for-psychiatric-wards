"""
Video clip dataset: reads the frames written by prepare_data.py and returns
(clip, label) pairs for TSMMobileNetV3.

Sources:
  * Segment-based frame sampling (train: random frame per segment, eval: center frame)
    as in the official TSM code, ops/dataset.py (_sample_indices / _get_val_indices)
      https://github.com/mit-han-lab/temporal-shift-module/blob/master/ops/dataset.py
    which follows Temporal Segment Networks:
      Paper: Wang et al., "Temporal Segment Networks: Towards Good Practices for Deep Action
             Recognition", ECCV 2016 (arXiv:1608.00859)

Clip shape convention: (T, 3, H, W), T = n_segment; a DataLoader batches it to (B, T, 3, H, W).
"""

import csv
import random
import tempfile
from pathlib import Path

import numpy as np  # type: ignore[import-not-found,import-untyped]
import torch  # type: ignore[import-not-found,import-untyped]
from torch.utils.data import Dataset  # type: ignore[import-not-found,import-untyped]
from torchvision.io import ImageReadMode, read_image  # type: ignore[import-not-found,import-untyped]

from utils import FRAME_NAME_FORMAT, SPLIT_CSV_HEADER, make_dummy_dataset, set_seed


# ImageNet statistics, because the backbone is pretrained on ImageNet
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FLIP_PROB = 0.5

# strong augmentation (config strong_aug); every frame of a clip gets the same values
CROP_SCALE = (0.66, 1.0)         # crop side / short side of the frame (TSM's smallest is 0.66)
COLOR_JITTER = 0.2               # brightness, contrast, saturation factors in 1 +- this
GRAY_WEIGHTS = (0.299, 0.587, 0.114)

SPLIT_NAMES = ("train", "val", "test")
SPLIT_TOLERANCE = 0.005          # check_split: allowed difference of a share (0.5 % points)
SAME_FOOTAGE_NAME = "same_footage.csv"   # in splits_dir: pairs of long videos with the same footage


def read_split_csv(path):
    """Read one split file written by prepare_data.py.

    Args:
        path (str or Path): train.csv, val.csv or test.csv.

    Returns:
        list of tuple: (video_id (str), label (int), num_frames (int)) per video.

    Raises:
        ValueError: If the header is wrong or the file has no videos.
    """
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = tuple(next(reader))
        if header != SPLIT_CSV_HEADER:
            raise ValueError(f"{path}: expected header {SPLIT_CSV_HEADER}, got {header}")
        rows = [(video_id, int(label), int(num_frames)) for video_id, label, num_frames in reader]
    if not rows:
        raise ValueError(f"{path}: no videos listed")
    return rows


def source_video(video_id):
    """Name of the long video a clip was cut from.

    Args:
        video_id (str): E.g. train/Fight/fight_0002_t0007500 (the folders may be missing).

    Returns:
        str: The clip name up to "_t<start time>", e.g. fight_0002.
    """
    return video_id.rsplit("/", 1)[-1].rsplit("_t", 1)[0]


def read_same_footage(path):
    """Read the pairs of long videos that show the same footage (e.g. one fight uploaded twice).

    Args:
        path (str or Path): CSV with the columns video_a, video_b.

    Returns:
        list of tuple: (video_a, video_b), e.g. ("fight_0536", "fight_0860").
    """
    with open(path, "r", newline="", encoding="utf-8") as f:
        return [(row["video_a"], row["video_b"]) for row in csv.DictReader(f)]


def check_split(splits_dir, shares):
    """Check that a split follows the rules of the project (config key split_shares).

    Args:
        splits_dir (str or Path): Folder with train.csv, val.csv and test.csv, and optionally
            same_footage.csv (see read_same_footage).
        shares (list of float): Wanted share of the clips in train, val and test.

    Returns:
        str: One line with the size and the class ratio of every set.

    Raises:
        FileNotFoundError: If one of the three CSVs is missing.
        ValueError: If a set doesn't have its share of the clips, the classes are not in the
            same ratio in all sets, a source video is in two sets, or two videos with the same
            footage are in different sets.
    """
    if len(shares) != len(SPLIT_NAMES) or abs(sum(shares) - 1) > 1e-6:
        raise ValueError(f"split_shares must be 3 numbers with the sum 1, got {shares}")
    rows = {name: read_split_csv(Path(splits_dir) / f"{name}.csv") for name in SPLIT_NAMES}
    total = sum(len(r) for r in rows.values())
    positive = sum(label == 1 for r in rows.values() for _, label, _ in r) / total
    problems, report, home = [], [], {}
    for name, want in zip(SPLIT_NAMES, shares):
        share = len(rows[name]) / total
        ratio = sum(label == 1 for _, label, _ in rows[name]) / len(rows[name])
        report.append(f"{name} {len(rows[name])} clips = {share:.1%}, {ratio:.1%} Fight")
        if abs(share - want) > SPLIT_TOLERANCE:
            problems.append(f"{name} has {share:.1%} of the clips, not {want:.0%}")
        if abs(ratio - positive) > SPLIT_TOLERANCE:
            problems.append(f"{name} has {ratio:.1%} Fight clips, all sets together {positive:.1%}")
        if len({video_id for video_id, _, _ in rows[name]}) < len(rows[name]):
            problems.append(f"{name} lists a clip twice")
        for video in sorted({source_video(video_id) for video_id, _, _ in rows[name]}):
            if home.setdefault(video, name) != name:
                problems.append(f"{video} is in {home[video]} and in {name}")
    same_footage = Path(splits_dir) / SAME_FOOTAGE_NAME
    if same_footage.is_file():
        pairs = read_same_footage(same_footage)
        problems += [f"{a} ({home[a]}) and {b} ({home[b]}) show the same footage"
                     for a, b in pairs if a in home and b in home and home[a] != home[b]]
        report.append(f"{len(pairs)} pairs of videos with the same footage kept together")
    if problems:
        raise ValueError(f"{splits_dir} breaks the rules of the split: " + "; ".join(problems[:5]))
    return "split: " + " | ".join(report)


def sample_indices(num_frames, n_segment, train):
    """Choose which T frames of a video form the clip (one frame per equal-length segment).

    Source: TSM's ops/dataset.py, _sample_indices (train) and _get_val_indices (eval).
    Change (23.12.2026): TSM's train mode rounds the segment length down (62 frames / 25 =
    2 frames per segment), so the last frames of a clip were never picked. Here segment i is
    exactly frames [i * n / T, (i + 1) * n / T) (rounded down), so every frame can be picked.
    With n a multiple of T (e.g. 75 / 25) this is the same as TSM.

    Args:
        num_frames (int): Frames available for the video (>= 1).
        n_segment (int): T, frames to pick.
        train (bool): True = random frame inside each segment (augmentation),
            False = the center frame of each segment (deterministic).

    Returns:
        list of int: T frame indices in [0, num_frames), non-decreasing.
            When num_frames < T some frames are repeated.

    Raises:
        AssertionError: If num_frames < 1.
    """
    assert num_frames >= 1, f"video has no frames (num_frames={num_frames})"
    if train and num_frames >= n_segment:
        starts = np.arange(n_segment) * num_frames // n_segment         # (T,)
        ends = np.arange(1, n_segment + 1) * num_frames // n_segment    # (T,), ends > starts
        return [int(i) for i in np.random.randint(starts, ends)]
    # center of each segment (also used in training when the video is shorter than T)
    tick = num_frames / n_segment
    return [int(tick / 2 + tick * i) for i in range(n_segment)]


def load_frames(video_dir, indices):
    """Read the chosen frames of one video from its JPG folder.

    Args:
        video_dir (Path): Folder holding 000000.jpg, 000001.jpg, ...
        indices (list of int): Frame numbers to read (length T).

    Returns:
        Tensor: (T, 3, H, W), uint8, RGB.
    """
    frames = [read_image(str(video_dir / FRAME_NAME_FORMAT.format(i)), ImageReadMode.RGB)
              for i in indices]
    return torch.stack(frames)   # (T, 3, H, W)


def draw_from_pool(videos, pool, rng):
    """Replace the clips of one class by a new random choice of windows of the same videos.

    Every source video keeps its number of clips, so the class balance and the weight of every
    video stay the same; only the windows change.

    Args:
        videos (list of tuple): Training clips (video_id, label, num_frames).
        pool (list of tuple): All clips of one class, in the same form. The source video is
            the name up to "_t<start time>", e.g. fight_0002 for .../fight_0002_t0007500.
        rng (random.Random): Random generator.

    Returns:
        list of tuple: The clips of the other classes, then the drawn ones.

    Raises:
        ValueError: If the pool has several classes, clips of another split, or fewer clips
            of a source video than `videos`.
    """
    labels = {label for _, label, _ in pool}
    if len(labels) != 1 or any(not video_id.startswith("train") for video_id, _, _ in pool):
        raise ValueError(f"the pool must hold train clips of one class, got labels {labels}")
    by_source = {}
    for row in sorted(pool):
        by_source.setdefault(source_video(row[0]), []).append(row)
    wanted = {}
    for video_id, label, _ in videos:
        if label in labels:
            wanted[source_video(video_id)] = wanted.get(source_video(video_id), 0) + 1
    drawn = []
    for name, count in sorted(wanted.items()):
        if len(by_source.get(name, [])) < count:
            raise ValueError(f"the pool has fewer than {count} clips of {name}")
        drawn += rng.sample(by_source[name], count)
    return [row for row in videos if row[1] not in labels] + drawn


def jitter_clip(clip, size):
    """Random crop of random size, resized to a square, and a mild random color change.

    Args:
        clip (Tensor): (T, 3, H, W), uint8.
        size (int): Output height and width.

    Returns:
        Tensor: (T, 3, size, size), float32 in [0, 255]. All frames get the same crop and the
            same color factors (the contrast pivot is the mean of the whole clip).
    """
    _, _, h, w = clip.shape
    side = round(np.random.uniform(*CROP_SCALE) * min(h, w))
    top, left = np.random.randint(h - side + 1), np.random.randint(w - side + 1)
    out = clip[:, :, top:top + side, left:left + side].float()
    out = torch.nn.functional.interpolate(out, size=(size, size), mode="bilinear",
                                          align_corners=False, antialias=True)
    brightness, contrast, saturation = (
        float(f) for f in np.random.uniform(1 - COLOR_JITTER, 1 + COLOR_JITTER, size=3))
    weights = torch.tensor(GRAY_WEIGHTS).view(1, 3, 1, 1)   # (1, 3, 1, 1)
    out = out * brightness
    mean = (out * weights).sum(dim=1).mean()                # scalar, the whole clip
    out = mean + contrast * (out - mean)
    gray = (out * weights).sum(dim=1, keepdim=True)         # (T, 1, size, size)
    return (gray + saturation * (out - gray)).clamp(0, 255)


def letterbox_clip(clip, height, width):
    """Fit the whole frame into height x width without distortion; fill the rest with black.

    The frame is scaled by one factor so that it just fits, then centered; nothing is cut.
    A 455x256 frame into 256x455 stays as it is; a 4:3 frame gets black bars left and right;
    a portrait frame (256 wide, 455 high) shrinks to about 144x256 with wide bars.

    Args:
        clip (Tensor): (T, 3, H, W), uint8.
        height (int): Output height.
        width (int): Output width.

    Returns:
        Tensor: (T, 3, height, width), float32 in [0, 255]; the bars are 0 (black).
    """
    _, _, h, w = clip.shape
    scale = min(height / h, width / w)
    new_h, new_w = min(height, round(h * scale)), min(width, round(w * scale))
    out = clip.float()
    if (new_h, new_w) != (h, w):
        out = torch.nn.functional.interpolate(out, size=(new_h, new_w), mode="bilinear",
                                              align_corners=False, antialias=True)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    # pad = (left, right, top, bottom) for the last two dims
    return torch.nn.functional.pad(out, (left, width - new_w - left, top, height - new_h - top))


def transform_clip(clip, size, train, strong_aug=False, input_size=None):
    """Bring a clip to the model's input size, optionally flip, and normalize it.

    With input_size (config input_size, [height, width]): the whole frame is letterboxed
    (letterbox_clip), with no crop and no scale or color jitter; train adds only the random
    horizontal flip.
    Without input_size (the old way, kept for checkpoints trained before 23.12.2026): a square
    crop of side `size`, random in train (with strong_aug: jitter_clip), centered in eval.
    Every frame gets the same crop and flip, so motion between frames is kept.

    Args:
        clip (Tensor): (T, 3, H, W), uint8; without input_size H >= size and W >= size.
        size (int): Side of the square crop; not used with input_size.
        train (bool): Use the random (training) augmentation.
        strong_aug (bool): Add scale and color jitter; only used with train and without
            input_size. Default False.
        input_size (list of int, optional): [height, width] of the letterboxed input.

    Returns:
        Tensor: (T, 3, height, width) with input_size, else (T, 3, size, size); float32,
            ImageNet-normalized.

    Raises:
        AssertionError: If the frames are smaller than `size` (without input_size).
        ValueError: If strong_aug is used together with input_size.
    """
    if input_size:
        if strong_aug:
            raise ValueError("strong_aug (crop + color jitter) is switched off with input_size")
        height, width = input_size
        clip = letterbox_clip(clip, height, width)              # (T, 3, height, width)
        if train and np.random.rand() < FLIP_PROB:              # the only augmentation
            clip = clip.flip(dims=[3])
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)     # (1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)       # (1, 3, 1, 1)
        return (clip / 255 - mean) / std

    # ---- old way: square crop (random crop / strong_aug in train, center crop in eval) ----
    _, _, h, w = clip.shape
    assert h >= size and w >= size, f"frames are {h}x{w}, smaller than the crop size {size}"

    # crop
    if train and strong_aug:
        clip = jitter_clip(clip, size)                        # (T, 3, size, size)
    else:
        if train:
            top = np.random.randint(h - size + 1)
            left = np.random.randint(w - size + 1)
        else:
            top, left = (h - size) // 2, (w - size) // 2
        clip = clip[:, :, top:top + size, left:left + size]   # (T, 3, size, size)

    # flip
    if train and np.random.rand() < FLIP_PROB:
        clip = clip.flip(dims=[3])

    # normalize
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)   # (1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)     # (1, 3, 1, 1)
    return (clip.float() / 255 - mean) / std


class VideoDataset(Dataset):
    """One item = one video, as a clip of T frames plus its class label.

    Args:
        csv_path (str or Path): Split file (train.csv / val.csv / test.csv).
        frames_dir (str or Path): Root of the extracted frames (config `frames_dir`).
        n_segment (int): T, frames per clip.
        image_size (int): Square crop size fed to the model (not used with input_size).
        train (bool): Random sampling + augmentation (True) or deterministic (False).
        strong_aug (bool): Stronger training augmentation (see transform_clip). Default False.
        input_size (list of int, optional): [height, width]: letterbox the whole frame
            (see transform_clip). Default None = square crop of image_size.
        random_frames (bool): In train, a random frame per segment (True) or always the
            center frame, as in eval (False). Default True.

    Item:
        tuple: clip (Tensor, (T, 3, H, W), float, normalized; H, W = input_size or
            image_size), label (int).
    """

    def __init__(self, csv_path, frames_dir, n_segment, image_size, train, strong_aug=False,
                 input_size=None, random_frames=True):
        self.videos = read_split_csv(csv_path)
        self.frames_dir = Path(frames_dir)
        self.n_segment = n_segment
        self.image_size = image_size
        self.train = train
        self.strong_aug = strong_aug
        self.input_size = input_size or None
        self.random_frames = random_frames

    def __len__(self):
        """Number of videos in the split.

        Returns:
            int: Number of videos.
        """
        return len(self.videos)

    def __getitem__(self, index):
        """Load and transform one video's clip.

        Args:
            index (int): Video index in [0, len(self)).

        Returns:
            tuple: clip (Tensor, (T, 3, H, W), float), label (int).
        """
        video_id, label, num_frames = self.videos[index]
        indices = sample_indices(num_frames, self.n_segment, self.train and self.random_frames)
        clip = load_frames(self.frames_dir / video_id, indices)       # (T, 3, H, W), uint8
        return transform_clip(clip, self.image_size, self.train, self.strong_aug,
                              self.input_size), label


# ---------------------------------------------------------------------------
# Self-test:  python dataset.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    set_seed(0)

    # 1) eval sampling picks the segment centers: 32 frames / 8 segments -> 2, 6, ..., 30
    expected = [2, 6, 10, 14, 18, 22, 26, 30]
    got = sample_indices(32, 8, train=False)
    assert got == expected, f"expected {expected}, got {got}"
    print("[1] sample_indices eval ... OK")

    # 2) train sampling: one index inside each 4-frame segment; short videos repeat frames
    for _ in range(100):
        got = sample_indices(32, 8, train=True)
        assert all(4 * i <= idx < 4 * (i + 1) for i, idx in enumerate(got)), f"bad indices {got}"
    got = sample_indices(3, 8, train=True)
    assert len(got) == 8 and min(got) >= 0 and max(got) <= 2, f"short video indices {got}"
    # 2b) 62 frames / 25 segments (a 25 fps clip): every frame can be picked, each index stays
    #     inside its own exact segment
    seen = set()
    for _ in range(300):
        got = sample_indices(62, 25, train=True)
        assert all(i * 62 // 25 <= idx < (i + 1) * 62 // 25 for i, idx in enumerate(got)), got
        seen.update(got)
    assert seen == set(range(62)), f"frames never picked: {sorted(set(range(62)) - seen)}"
    print("[2] sample_indices train + short video + exact segments ... OK")

    # 3) transform_clip: shapes, deterministic center crop, same crop/flip on every frame
    frame = torch.randint(0, 256, (1, 3, 72, 80), dtype=torch.uint8)
    clip = frame.repeat(4, 1, 1, 1)                         # (T=4, 3, 72, 80), identical frames
    out = transform_clip(clip, 64, train=True)
    assert out.shape == (4, 3, 64, 64) and out.dtype == torch.float32, f"bad output {out.shape}"
    assert all(torch.equal(out[0], out[t]) for t in range(4)), "frames got different crop/flip"
    same = torch.equal(transform_clip(clip, 64, False), transform_clip(clip, 64, False))
    assert same, "eval transform is not deterministic"
    print("[3] transform_clip shapes + consistency ... OK")

    # 4) normalization: a frame equal to the ImageNet mean becomes ~0
    mean_frame = (torch.tensor(IMAGENET_MEAN) * 255).round().to(torch.uint8)
    mean_clip = mean_frame.view(1, 3, 1, 1).expand(2, 3, 64, 64)    # (2, 3, 64, 64)
    normalized = transform_clip(mean_clip, 64, train=False)
    assert normalized.abs().max() < 0.01, f"mean frame should map to ~0, max {normalized.abs().max()}"
    print("[4] transform_clip normalization ... OK")

    # 5) a crop larger than the frame must fail loudly
    try:
        transform_clip(clip, 100, train=False)
        raise RuntimeError("expected an AssertionError for crop 100 > frame 72x80")
    except AssertionError:
        pass
    print("[5] too-small frames rejected ... OK")

    # 5b) strong augmentation: shape, the same for every frame, different from call to call,
    #     close to the original colors, and without effect in eval mode
    out = transform_clip(clip, 64, train=True, strong_aug=True)
    assert out.shape == (4, 3, 64, 64) and out.dtype == torch.float32, f"bad output {out.shape}"
    assert all(torch.allclose(out[0], out[t]) for t in range(4)), "frames were changed differently"
    assert not torch.allclose(out, transform_clip(clip, 64, True, True)), "augmentation not random"
    gray = torch.full((2, 3, 72, 80), 100, dtype=torch.uint8)
    values = torch.stack([jitter_clip(gray, 64) for _ in range(200)])
    assert 79.9 < values.min() < 90 and 110 < values.max() < 120.1, (
        f"gray 100 should become 80 to 120: {values.min()} to {values.max()}")
    assert torch.equal(transform_clip(clip, 64, False, True), transform_clip(clip, 64, False)), (
        "strong_aug must not change the evaluation")
    print("[5b] strong augmentation ... OK")

    # 5e) letterbox: the whole frame kept, no distortion, black bars, only the flip in train
    def black_share(out):
        """Part of the pixels that are black bars (normalized black)."""
        black = ((0 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)).view(1, 3, 1, 1)
        return torch.isclose(out, black.expand_as(out), atol=1e-4).all(dim=1).float().mean()

    for (h, w), bars in (((256, 455), 0.0), ((256, 341), 1 - 341 / 455),
                         ((455, 256), 1 - 144 / 455)):
        frames = torch.randint(1, 256, (2, 3, h, w), dtype=torch.uint8)
        out = transform_clip(frames, 224, train=False, input_size=[256, 455])
        assert out.shape == (2, 3, 256, 455), f"{h}x{w}: bad shape {out.shape}"
        assert abs(black_share(out) - bars) < 0.01, f"{h}x{w}: {black_share(out):.3f} black"
    frames = torch.randint(1, 256, (2, 3, 256, 455), dtype=torch.uint8)
    plain = transform_clip(frames, 224, train=False, input_size=[256, 455])
    assert torch.allclose(plain, transform_clip(frames, 224, False, input_size=[256, 455]))
    for _ in range(20):        # train: the frame itself or its mirror image, nothing else
        out = transform_clip(frames, 224, train=True, input_size=[256, 455])
        assert torch.allclose(out, plain) or torch.allclose(out, plain.flip(dims=[3]))
    try:
        transform_clip(frames, 224, train=True, strong_aug=True, input_size=[256, 455])
        raise RuntimeError("expected ValueError for strong_aug with input_size")
    except ValueError:
        pass
    print("[5e] letterbox + flip only ... OK")

    # 5c) draw_from_pool: same clips per video, other class untouched, new choice every time
    videos = [("train/Fight/f1_t0", 1, 8), ("train/NonFight/f1_t1", 0, 8),
              ("train/NonFight/f2_t0", 0, 8), ("train/NonFight/f2_t1", 0, 8)]
    pool = [(f"train_pool/NonFight/f{v}_t{i}", 0, 8) for v in (1, 2, 3) for i in range(20)]
    rng = random.Random(0)
    first, second = (draw_from_pool(videos, pool, rng) for _ in range(2))
    for rows in (first, second):
        assert rows[0] == videos[0] and len(set(rows)) == 4, f"bad draw {rows}"
        assert [r[0].split("/")[-1][:2] for r in rows[1:]] == ["f1", "f2", "f2"], f"bad {rows}"
    assert first != second, "every draw should be different"
    for bad in (pool[:20], pool + [("train/Fight/f1_t9", 1, 8)], [("val/NonFight/f1_t1", 0, 8)]):
        try:
            draw_from_pool(videos, bad, rng)
            raise RuntimeError(f"expected ValueError for the pool {bad[:2]}")
        except ValueError:
            pass
    print("[5c] draw_from_pool ... OK")

    # 5d) check_split: a correct split passes, every broken rule is found
    def write_sets(folder, sets):
        """sets: name -> list of (source video, NonFight clips, Fight clips)."""
        folder.mkdir()
        for name, sources in sets.items():
            lines = [f"{name}/x/{v}_t{label}{i:03d},{label},8\n" for v, *counts in sources
                     for label in (0, 1) for i in range(counts[label])]
            (folder / f"{name}.csv").write_text("video_id,label,num_frames\n" + "".join(lines),
                                                encoding="utf-8")
        return folder

    with tempfile.TemporaryDirectory() as tmp:
        good = {"train": [("a", 36, 24)], "val": [("b", 12, 8)], "test": [("c", 12, 8)]}
        assert "train 60 clips = 60.0%, 40.0% Fight" in check_split(
            write_sets(Path(tmp) / "good", good), [0.6, 0.2, 0.2])
        for i, (change, message) in enumerate((
                ({"val": [("b", 24, 16)]}, "of the clips"),
                ({"val": [("b", 10, 10)]}, "Fight clips"),
                ({"val": [("a", 12, 8)]}, "a is in train and in val"))):
            try:
                check_split(write_sets(Path(tmp) / f"bad{i}", {**good, **change}), [0.6, 0.2, 0.2])
                raise RuntimeError(f"expected ValueError for {change}")
            except ValueError as err:
                assert message in str(err), f"wrong message for {change}: {err}"
        for i, (pair, passes) in enumerate(((("a", "a2"), True), (("a", "b"), False))):
            folder = write_sets(Path(tmp) / f"pairs{i}",
                                {**good, "train": [("a", 18, 12), ("a2", 18, 12)]})
            (folder / SAME_FOOTAGE_NAME).write_text("video_a,video_b\n" + ",".join(pair) + "\n",
                                                    encoding="utf-8")
            try:
                check_split(folder, [0.6, 0.2, 0.2])
                assert passes, f"{pair} in different sets was not found"
            except ValueError as err:
                assert not passes and "same footage" in str(err), f"{pair}: {err}"
    print("[5d] check_split ... OK")

    with tempfile.TemporaryDirectory() as tmp:
        frames_dir, splits_dir = make_dummy_dataset(tmp, videos_per_class=2, num_frames=8)

        # 6) read_split_csv + load_frames on the fake dataset
        rows = read_split_csv(splits_dir / "train.csv")
        assert len(rows) == 4 and {label for _, label, _ in rows} == {0, 1}, f"bad rows {rows}"
        frames = load_frames(frames_dir / rows[0][0], [0, 3, 7])
        assert (frames.shape == (3, 3, 72, 80) and frames.dtype == torch.uint8), (
            f"bad frames {frames.shape} {frames.dtype}")
        print("[6] read_split_csv + load_frames ... OK")

        # 7) VideoDataset items and a DataLoader batch have the model's input shape
        ds = VideoDataset(splits_dir / "val.csv", frames_dir, n_segment=4, image_size=64,
                          train=False)
        clip, label = ds[0]
        assert (len(ds) == 4 and clip.shape == (4, 3, 64, 64) and label == 0), (
            f"bad item: len {len(ds)}, clip {tuple(clip.shape)}, label {label}")
        clips, labels = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
        assert (clips.shape == (4, 4, 3, 64, 64) and labels.tolist() == [0, 0, 1, 1]), (
            f"bad batch: {tuple(clips.shape)}, labels {labels.tolist()}")
        print("[7] VideoDataset + DataLoader batch ... OK")

    print("All 7 checks passed.")
