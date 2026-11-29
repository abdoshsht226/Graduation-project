# TAVE ML

The AI/ML part of **TAVE**, a wearable wristband that works as a computer mouse:
the wrist moves the cursor (IMU, classical signal processing, handled by the firmware team) and
forearm muscle activity (EMG) gives clicks and gestures. This repository recognizes gestures
from EMG and turns them into actions: **left click, right click and scroll**.

## Status (read this first)

- The whole pipeline is implemented and **tested on synthetic (fake) data only**.
- **No real-data results yet.** Any accuracy printed on the synthetic dataset (for example 100%)
  means nothing; the fake gestures are deliberately easy to separate.
- The Mendeley loader is config-driven, but its config (sampling rate, file format, file-name
  patterns, gesture names) still has to be filled in after inspecting the downloaded files.
- Loaders for EMG-EPN-612 and the Meta dataset, personalization, TinyML, the CNN and the
  stretch items are stubs with a TODO note.
- Values marked `TODO` or `verify` in `configs/` were not confirmed against the real files.

## What it does

```
EMG window --> features --> classifier (rest / grip / finger_abduction) --> action engine --> events
```

| Action | How it is produced |
|---|---|
| Left click | `grip` released in under 500 ms |
| Right click | `grip` held for 500 ms or more (fires once, while held) |
| Scroll | `finger_abduction` held while the wrist moves up/down (the IMU gives direction and speed) |

The model outputs only a gesture id and a confidence. What a gesture *does* comes from the
editable mapping in `configs/action_map.yaml`, so a user can remap gestures without retraining.
`grip` and `finger_abduction` are **candidates**: confirm them with `scripts/select_gestures.py`
on real data.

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
Expected: all 13 tests pass.

## Using real data (Mendeley, 4 channels)

1. Download the dataset from https://data.mendeley.com/datasets/ckwc76xr2z/2 and unzip it into
   `data/raw/mendeley_ckwc76xr2z/`.
2. See how it is organised: `python scripts/inspect_mendeley.py data/raw/mendeley_ckwc76xr2z`
3. Fill in `configs/datasets/mendeley_4ch.yaml` and `configs/actions_mendeley.yaml`:
   `fs`, `reader`, `file_glob`, `subject_regex`, `gesture_regex`, `gesture_map`
   (plus `skiprows` / `usecols` / `mat_key` if needed).
4. Rank the gestures on people not seen in training:
   `python -m scripts.select_gestures --config configs/datasets/mendeley_4ch.yaml`
5. Train and evaluate the weekend model:
   `python -m src.training.train_actions --config configs/actions_mendeley.yaml`
   (prints accuracy, recall per gesture, confusion matrix, false-activation rate; saves
   `results/action_model.joblib`)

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
    serving/           Prediction schema, inference wrapper, action engine
    personalization/   [PICK 1] stub
    tinyml/            [PICK 1] stub
    stretch/           [STRETCH] stubs
  notebooks/     placeholders for exploration
  tests/         13 tests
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

- Left click fires on release (the system cannot know it is not a long press until then).
- The firmware must freeze cursor movement while scroll mode is active.
- `bandpass` uses zero-phase filtering (offline). A live system needs a causal filter.
- Where the gesture-to-action mapping lives (band firmware or desktop app) is still an open team decision.
- Nothing here talks to the band, the desktop app or the web app yet.

## Datasets

- Mendeley sEMG hand gestures, 4 channels, 40 people: https://data.mendeley.com/datasets/ckwc76xr2z/2
- EMG-EPN-612, Myo armband, 612 people: https://doi.org/10.5281/zenodo.4023305
- Meta generic neuromotor interface, 16-channel wristband: https://github.com/facebookresearch/generic-neuromotor-interface

Check each dataset's license and citation requirements before publishing results.

