# Real-time violence detection with TSM + MobileNetV3

A MobileNetV3 image backbone (ImageNet-pretrained) with the Temporal Shift Module (TSM)
inserted into its residual blocks. It classifies short video clips as violence / non-violence
and runs in real time.

## Setup

```
pip install -r requirements.txt
```

## Data

Put the raw videos in `data/raw` (set by `raw_dir` in `config.yaml`) in one of two layouts.
The class folder names must match `classes` in the config (default `[NonFight, Fight]`).

```
A) split folders (e.g. RWF-2000)       B) class folders only (e.g. RLVS)
   data/raw/train/Fight/*.avi             data/raw/Fight/*.mp4
   data/raw/train/NonFight/*.avi          data/raw/NonFight/*.mp4
   data/raw/val/Fight/*.avi
   data/raw/val/NonFight/*.avi
```

- **Layout A:** if there is no `test` folder, the official `val` folder is used as the test
  split, and a new validation split (`val_ratio`) is taken from train.
- **Layout B:** test (`test_ratio`) and validation (`val_ratio`) are taken at random.

All random splits are stratified by class and seeded.

### The 60/20/20 split of the ROSE videos

Use `--config config_rose.yaml` for every new model. Its split uses all clips the 1000 long
videos can give:

| Set | Clips | Share | NonFight | Fight | Fight share |
|---|---|---|---|---|---|
| train | 13,288 | 60% | 7,696 | 5,592 | 42.1% |
| val | 4,430 | 20% | 2,566 | 1,864 | 42.1% |
| test | 4,430 | 20% | 2,566 | 1,864 | 42.1% |

- All clips of one long video are in the same set (`data/rose_splits_602020/videos.csv`).
- Some long videos show the same footage (one fight uploaded twice). The 28 pairs found so far are
  listed in `same_footage.csv` and stay in the same set. There may be a few more.
- The split was made once by `make_split.py` and stays fixed, so models can be compared. The script
  refuses to overwrite it.
- `train.py` and `test.py` stop if the split breaks these rules (config key `split_shares`).
  `test.py` also refuses a model trained on another split: it may have seen the test videos.
- Results on the old split (`data/rose_splits`, the official ROSE sets; everything in `runs/bots`
  and `checkpoints/rose`) can't be compared with results on this one.
- Don't delete `data/rose_frames`: most frame folders in `data/rose_frames_602020` are links to it.

## Run

| Step | Command | Output |
|---|---|---|
| 1. Extract frames + make splits (once) | `python prepare_data.py` | `data/frames/`, `data/splits/{train,val,test}.csv` |
| 2. Train | `python train.py` | `checkpoints/last.pt`, `checkpoints/best.pt` (best val accuracy), `checkpoints/history.json`, `checkpoints/accuracy_{train,val,test}.png` |
| 2b. Or sweep hyperparameters | `python sweep.py --preset essential` | `runs/<name>/` per run, `runs/summary.csv` (sorted by val accuracy) |
| 3. Test | `python test.py` | printed report + `results/test_metrics.json` |
| 3b. Confusion matrices of all trained models | `python confusion_matrices.py` | `results/confusion_matrices/`: PNG + JSON per model and split, `summary.csv` (test: only the best model by val accuracy) |
| 4. Live demo | `python infer.py --source video.mp4` or `--source 0` (webcam) | window with the label; `q` quits |
| Speed | `python benchmark.py` | latency per clip, clips/s, frames/s |

All settings live in `config.yaml`. Every script takes `--config other.yaml`.

After a sweep, pick the best run by its **validation** score, then test only that one:
`python test.py --checkpoint runs/<name>/best.pt`. Choosing by test score would make the
test result optimistic. Re-running the same sweep command skips finished runs, so an
interrupted sweep can be resumed.
`test.py` and `infer.py` also take `--checkpoint path.pt` (default: `checkpoints/best.pt`).

### Overfitting and underfitting

`train.py` redraws `<checkpoint_dir>/learning_curves.png` after every epoch. It shows the train
and val loss, the train and val accuracy, the gap between them and the val accuracy of each
class, with a short verdict (a rule of thumb, based on the loss):

| What you see | Meaning |
|---|---|
| Train and val loss both still falling | still underfitting: train longer |
| Train and val accuracy both low and close together | underfitting: larger model, higher lr |
| Val loss rising while train loss falls, gap growing (gray area) | overfitting: more augmentation, dropout, weight decay or data; stop earlier |

"train (clean)" is scored on 1000 fixed train clips without augmentation or dropout, like val.
The usual training accuracy ("augmented") is lower and hides part of the overfitting.
The test split is scored once, after the last epoch, with `best.pt`
(`<checkpoint_dir>/test_metrics.json`); sweeps don't score it at all.
To draw a finished run again: `python learning_curves.py <history.json or train log>`.

### Optional training settings

These config keys may be left out; the defaults are in `utils.OPTIONAL_DEFAULTS`.

| Key | Default | Effect |
|---|---|---|
| `select_by` | `accuracy` | val score that chooses `best.pt`: `accuracy` or `balanced_accuracy` (mean of the Fight and NonFight accuracies) |
| `strong_aug` | `false` | training only: random crop size (66-100% of the short side) and mild brightness / contrast / saturation changes, the same for all frames of a clip |
| `split_shares` | `[]` (no check) | shares of train, val and test, e.g. `[0.6, 0.2, 0.2]`; `train.py` and `test.py` stop if the split doesn't have them, if the Fight share differs between the sets, or if a long video or the same footage is in two sets |
| `nonfight_pool` | empty | training only: CSV with all NonFight train windows, only for the old split (the new one uses all clips already); every epoch draws new ones, as many per video as in `train.csv` |

Single values can be changed for one run: `python train.py --config config_rose.yaml --set seed=1 lr=0.005`.
`--no-test` skips the final test.

### Training bots (cluster)

Two bots train the runs listed in `bots/Maors_bot.queue` and `bots/Matans_bot.queue`, one GPU
each, as Slurm jobs. They keep running after you log out.

| What | Command |
|---|---|
| Start, or continue after a stop | `bots/start_bots.sh` (both) or `bots/start_bots.sh Maors_bot` |
| Are they running? | `squeue -u $USER` |
| Watch a bot (Ctrl+C leaves the view, the bot goes on) | `tail -f bots/logs/Maors_bot.log` |
| Watch a training run | `tail -f runs/bots_602020/Maors_bot/<run>/log.txt` |
| All results so far | `python bot.py --summary`, or open `runs/bots_602020/summary.csv` |
| Stop a bot | `scancel -u $USER -n Maors_bot` |

Every run uses a frozen copy of the code (`bots/code_v1`, ...) and never the test split. After a
restart, finished runs are skipped and an interrupted run starts over. No run starts that would
end more than 20 hours after the first start; for a new series, use another `--out` folder or
rename `runs/bots_602020`. The cluster machine trains from its own disk; `bots/copy_frames.py` copies
the split and its frames there at the start of a job.

The first series of runs used the old split: queues in `bots/old_split`, results in `runs/bots`.

### Latency

Every step measures its latency, prints it and saves it:

| Step | Stages | Saved in |
|---|---|---|
| `prepare_data.py` | decode (with resize), save; per video | `<splits_dir>/prepare_latency.json` |
| `train.py`: train | data, transfer, forward, backward; every epoch | `<checkpoint_dir>/history.json` (`train_latency`) |
| `train.py`: val and clean train score | data, transfer, model; every epoch | `<checkpoint_dir>/history.json` (`val_latency`, `train_eval_latency`) |
| `train.py`: final test | data, transfer, model; once | `<checkpoint_dir>/test_metrics.json` (`latency`) |
| `sweep.py` | model, at the best epoch | `runs/summary.csv` (`val_model_clip_ms`) |
| `test.py` | data, transfer, model | `<results_dir>/<split>_metrics.json` (`latency`) |
| `confusion_matrices.py` | same as `test.py` | JSON files and `summary.csv` (`clip_ms`, `model_clip_ms`) |
| `infer.py` | read; preprocess, model | `<results_dir>/infer_latency.json` |
| `benchmark.py` | model, one clip at a time | printed only |

`data` is the time spent waiting for the DataLoader. Statistics are mean, median and 95th
percentile per batch, and the time per clip; the first batch (warm-up) is left out. Training,
val and test work on batches, so their time per clip is a throughput figure: for the delay in
live use, take `infer.py` or `benchmark.py`. Other programs on the same GPU distort all of them.

### Sweep presets

| Preset | Grid |
|---|---|
| `quick` | learning rate x weight decay |
| `lr_arch` | learning rate x MobileNetV3 small/large |
| `essential` (default) | learning rate x small/large x weight decay x dropout |
| `full` | essential grid x temporal segments (4/8) x TSM shift divisor (4/8) |

For custom sweeps, use `--grid`, for example:
`python sweep.py --grid lr=0.003,0.01,0.03 arch=small,large seed=0,1,2`.

## Files

| File | Contents |
|---|---|
| `tsm_mobilenetv3.py` | Model: MobileNetV3 (torchvision-compatible weights) + temporal shift |
| `dataset.py` | `VideoDataset`: TSN-style frame sampling, crop / flip, normalization |
| `prepare_data.py` | Frame extraction and train / val / test splitting |
| `make_split.py` | Makes the fixed 60/20/20 split from all clips of the long videos |
| `train.py` | Training loop (SGD + cosine LR, mixed precision on GPU), checkpoints |
| `learning_curves.py` | Loss, accuracy, train-val gap and accuracy by class per epoch in one image, with an over- / underfitting verdict; called by `train.py` every epoch |
| `plot_history.py` | Accuracy-per-epoch graphs (train / val / test); called by `train.py` every epoch, or `python plot_history.py <history.json or train log>` |
| `bot.py` | Works through a queue of training runs without supervision, summary of all runs |
| `make_nonfight_pool.py` | Cuts the NonFight train windows that `make_clips.py` left out, for `nonfight_pool` |
| `sweep.py` | Hyperparameter sweep: one training run per combination, summary table |
| `test.py` | Accuracy, precision / recall / F1 (positive class = `classes[1]`), confusion matrix |
| `confusion_matrices.py` | Confusion matrix images for every checkpoint in `checkpoints/` and `runs/`, summary table |
| `infer.py` | Sliding-window real-time inference on a video or webcam |
| `benchmark.py` | Speed measurement |
| `utils.py` | Shared code: config, seed, device, model / checkpoint loading, latency, metrics |
| `config.yaml` | All paths and hyperparameters |

## Self-tests

Every file checks itself on tiny fake data, with no dataset or download needed:

```
python tsm_mobilenetv3.py
python utils.py
python dataset.py
python prepare_data.py --self-test
python make_split.py --self-test
python train.py --self-test
python sweep.py --self-test
python bot.py --self-test
python learning_curves.py --self-test
python plot_history.py --self-test
python test.py --self-test
python confusion_matrices.py --self-test
python infer.py --self-test
python benchmark.py --self-test
```

## Sources

- **TSM:** Lin, Gan, Han, "TSM: Temporal Shift Module for Efficient Video Understanding",
  ICCV 2019 (arXiv:1811.08383). Code: https://github.com/mit-han-lab/temporal-shift-module
- **MobileNetV3:** Howard et al., "Searching for MobileNetV3", ICCV 2019 (arXiv:1905.02244).
  Code: torchvision `models/mobilenetv3.py`
- **TSN** (frame sampling): Wang et al., "Temporal Segment Networks", ECCV 2016 (arXiv:1608.00859)
- **SE blocks:** Hu, Shen, Sun, "Squeeze-and-Excitation Networks", CVPR 2018 (arXiv:1709.01507)
