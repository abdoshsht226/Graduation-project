# TAVE ML

The AI/ML part of **TAVE**, a wearable wristband that works as a computer mouse:
the wrist moves the cursor (IMU, classical signal processing, handled by the firmware team) and
forearm muscle activity (EMG) gives clicks and gestures. This repository recognizes gestures
from EMG and turns them into actions: **left click, right click and scroll**.

## Status (read this first)

- The pipeline runs on the real Mendeley data (4 channels, 40 people); results and limits are in
  `docs/results_mendeley.md`.
- Live gesture prediction (`src/serving/gesture_predictor.py`) works on played-back real recordings.
- Training a personal model from TAVE band recordings is ready (`configs/own_band.yaml`) but has only been
  tested on generated recordings: no band data yet.
- The band samples at 1000 Hz, so the main model is trained at 1000 Hz (the 2000 Hz dataset is resampled;
  `resample_to: 1000`). Accuracy is the same as at 2000 Hz (0.741 vs 0.742).
- The model decides on 300 ms windows (150 ms hop): fewer false clicks than 200 ms, but an action fires about
  0.6 s after the gesture starts, so gestures must be held about 0.6-0.7 s. Why and how it was compared:
  `docs/window_length.md`.
- Better gesture set (branch `accuracy-improvements`): drop fingers-together, scroll = holding the fist.
  Accuracy 0.90 (0.95 with gesture calibration) instead of 0.76: `docs/long_grip_scroll.md`.
- Loaders for EMG-EPN-612 and the Meta dataset, TinyML, the CNN and the stretch items are stubs with a TODO note.
- Values marked `TODO` or `verify` in `configs/` were not confirmed against the real files.

## What it does

```
EMG window --> features --> classifier (rest / grip / abduction / adduction) --> action engine --> events
```

Every action fires at the START of its gesture (no waiting for release):

| Action | Gesture (candidate) | Behaviour |
|---|---|---|
| Left click | `grip` | fires once, at gesture onset |
| Right click | `abduction` (fingers spread) | fires once, at gesture onset |
| Scroll | `adduction` (fingers together) | scroll mode while held; the IMU gives direction and speed |

The model outputs only a gesture id and a confidence. What a gesture *does* comes from the
editable mapping in `configs/action_map.yaml` (`press` = fire once at onset, `hold` = repeat while
held; `short` / `long` duration-based actions are also supported), so a user can remap gestures
without retraining. The three gestures are **candidates**: confirm them with
`scripts/select_gestures.py` on real data. They were chosen because they do not move the wrist
(the wrist moves the cursor through the IMU).

**Since model-v3** (this branch) the model uses only two gestures plus rest: `grip` (id 1) and `abduction`
(id 2, spread fingers). A short grip is a left click, a grip held 1.5 s is scroll, spread fingers are a right
click; fingers together (`adduction`) is no longer used. Every gesture's name, id, dataset index and config is
explained in `docs/gestures.md`.

## Quick start

```bash
git clone <your-repo-url>
cd Graduation-project
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q               # run the tests (from the repo root)
python -m src.training.train --config configs/datasets/synthetic.yaml   # end-to-end on fake data
```

Run commands from the repository root: the tests and configs use relative paths.
Expected: all 31 tests pass.

## Using real data (Mendeley, 4 channels)

The dataset has 40 people. Each file is one continuous 640 s session at 2000 Hz with 5 cycles of
10 gestures; the loader cuts it into one segment per (person, repetition, gesture) using the
timings of the authors' own segmentation script (`EMG_gesture_segmentation.m`).

1. Download the dataset from https://data.mendeley.com/datasets/ckwc76xr2z/2 and unzip it into
   `data/raw/` so that you have `data/raw/ckwc76xr2z-2/sEMG-dataset/...`
   (the configs point to that folder; change `root` if yours is named differently).
2. Optional quick look at the files: `python scripts/inspect_mendeley.py data/raw/ckwc76xr2z-2`
3. Rank all 10 gestures on people not seen in training:
   `python -m scripts.select_gestures --config configs/datasets/mendeley_4ch.yaml`
   (add `max_subjects: 5` in the config for a fast first run)
4. Train and evaluate the weekend model (rest / grip / abduction / adduction):
   `python -m src.training.train_actions --config configs/actions_mendeley.yaml`
   (prints accuracy, recall per gesture, confusion matrix, false-activation rate; saves
   `results/action_model.joblib`)
5. Accuracy versus reaction time (window length 50-300 ms), for the report:
   `python -m scripts.window_sweep --config configs/actions_mendeley.yaml`
6. Make gestures more separable: richer features, per-person rest calibration (imitates the
   deck's 'relax' step), other models (add `--models lda,rf,hgb` for gradient boosting):
   `python -m scripts.improve_experiments --config configs/datasets/mendeley_4ch.yaml`

Notes: the loader uses the `filtered` .mat files (fast; .csv works too, set `format: csv`) and
keeps seconds 1-5 of each 6 s gesture to skip onset and release. The whole session is
band-passed once (20-450 Hz) because the filtered data still contains a DC offset on one channel.

## Figures

`python -m scripts.make_figures` draws the report figures into `docs/figures/` (signal examples, gesture
ranking, gesture sets, confusion matrix, false events vs delay, sensitivity trade-off, gesture calibration,
live playback, window length, old vs new window). They are listed in `docs/results_mendeley.md`.

## Live gesture prediction (what the app calls)

The model only predicts WHICH gesture is active; the app maps gestures to actions (the user chooses).
`src/serving/gesture_predictor.py` loads a saved model, takes a few seconds of the user's relaxed hand
(calibration), then turns raw EMG chunks into events such as
`{"gesture_id": 1, "gesture": "grip", "confidence": 0.76, "timestamp_ms": 3800}`, sent each time the active
gesture changes (back to rest = id 0). Try it by playing back a real recording:

```
python -m scripts.demo_predict --person 3
```

Optional, recommended: `calibrate_gestures(...)` with 2-3 short holds of each gesture (about 30 s). On the
Mendeley data it raised accuracy for new people from 0.76 to 0.84 and cut false events by about 40%
(`--gesture-calibration` in the demo, numbers in `docs/results_mendeley.md`).

Calibration can be saved per user (`save_calibration` / `load_calibration`, a file of about 0.3 MB), so the
gesture step is needed only the first time. Each time the band is put on, the app loads the user's file and
still asks for the quick relaxed-hand step (`calibrate`), because the band sits a little differently every
time. A saved calibration is refused if the main model has changed (the user then calibrates again).

The stream must match the model: same sampling rate (1000 Hz, the band's rate; the predictor refuses any
other rate), same number and order of channels. See `docs/band_matching.md` for what
can and cannot be matched between the band's dry sensors and the training data. A model trained on Mendeley will not transfer to the TAVE band; for the band, record
the user with the band (docs/recording_protocol.md) and train on that.

## Training on the TAVE band (personal model)

A model trained on lab data will not transfer to the band, so for the band, record the user and train on
that:
1. Record with the app following `docs/recording_protocol.md`: one CSV per session,
   `data/own_recordings/subject-<ID>_session-<N>.csv`, columns `t_ms, ch0..ch3, gesture_id`.
2. `fs: 1000` (the band's rate) is set in `configs/own_band.yaml`; the loader checks it against `t_ms`.
3. `python -m src.training.train_actions --config configs/own_band.yaml`
   With one person it tests on repetitions not used for training (a personal model); with several people
   it tests on people not seen in training. The model is saved to `results/own_band_model.joblib`.
4. The app loads that file with `GesturePredictor.from_file(...)`, calibrates with 3-5 s of relaxed hand and
   streams the band's samples (same channel order as recorded).

## Adding another dataset (EMG-EPN-612, Meta, your own band)

Everything works on one standard format, `Recording(signal, labels, subject_id, fs)`.
To add a dataset you only need:
1. A loader in `src/datasets/` that returns a list of `Recording` (see `base.py`).
2. Register it in `src/datasets/__init__.py`.
3. A config in `configs/datasets/` (channels, sampling rate, windowing, optional
   `select: {n_pick: 6}` and `resample_to`).

Channel count and sampling rate always come from the config, never from the code.

## Project structure

```
Graduation-project/
  configs/       dataset configs, gesture registry, realtime settings, action map
  docs/          interface_contract.md (ML <-> firmware/apps), recording_protocol.md (own data)
  data/          raw / processed / own_recordings  (not committed)
  scripts/       inspect_mendeley.py, select_gestures.py
  src/
    pipeline.py        config -> windows (channel select, resample, band-pass, windowing)
    datasets/          standard Recording format + one loader per dataset
    preprocessing/     filters, windowing, channel selection
    features/          MAV, RMS, WL, ZC, SSC per channel
    models/            Random Forest / SVM, rest rejection (CNN is a stub)
    training/          person-wise splits, baseline, weekend model
    evaluation/        metrics, confusion, false activations, channel ablation, gesture selection
    realtime/          stream replay, debounce, fast and slow streaming classifiers
    serving/           gesture_predictor.py (what the app calls), schema, action engine
    personalization/   [PICK 1] stub
    tinyml/            [PICK 1] stub
    stretch/           [STRETCH] stubs
  notebooks/     placeholders for exploration
  tests/         31 tests
```

Tags used in the code: `[CORE]` must be built, `[PICK 1]` choose one of personalization or
TinyML, `[STRETCH]` only if time allows.

## Rules that matter

- **Split by person, never randomly.** `src/training/splits.py` checks for leakage. A random split
  puts the same person in train and test and inflates accuracy.
- **Report false activations, not only accuracy.** A mouse that clicks by accident is unusable.
- Public datasets are lab-grade and mostly static; they are a baseline, not proof that it works
  on the TAVE band. Own recordings with the real band (including with the arm moving) are the real test.
- Do not commit datasets or personal recordings (see `.gitignore`).

## Known limits

- Actions fire at onset, so a wrong detection is an immediate wrong click: the false-activation rate matters as much as accuracy. Switching directly between two gestures can briefly produce a wrong label; debouncing reduces this.
- Training uses held gestures (seconds 1-5 of each 6 s hold), so quick onsets are not covered; they need your own recordings of short squeezes.
- The firmware must freeze cursor movement while scroll mode is active.
- `bandpass` uses zero-phase filtering (offline). A live system needs a causal filter.
- Where the gesture-to-action mapping lives (band firmware or desktop app) is still an open team decision.
- Nothing here talks to the band, the desktop app or the web app yet.

## Datasets

- Mendeley sEMG hand gestures, 4 channels, 40 people: https://data.mendeley.com/datasets/ckwc76xr2z/2
- EMG-EPN-612, Myo armband, 612 people: https://doi.org/10.5281/zenodo.4023305
- Meta generic neuromotor interface, 16-channel wristband: https://github.com/facebookresearch/generic-neuromotor-interface

Check each dataset's license and citation requirements before publishing results.
