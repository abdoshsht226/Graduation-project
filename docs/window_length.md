# Window length: why the model uses 300 ms instead of 200 ms

This page records what the window is, how window lengths were compared, the results, and why the shipped model
changed from 200 ms to 300 ms windows. All numbers were measured with the code in this repository on the real
Mendeley data (40 people), with the model at the TAVE band's 1000 samples per second.

## 1. What the window is

The model never looks at a whole recording. It makes one decision at a time, each time looking only at the
most recent piece of signal, the **window**:

- **Window length** = how much signal one decision uses (now 300 ms = 300 samples at 1000 Hz).
- **Hop** = how often a new decision is made (now every 150 ms). The hop is half the window, so each window
  overlaps the previous one by half.
- From each window the code computes 52 numbers (signal strength of each sensor, the pattern across the 4
  sensors, frequency content) and the Random Forest decides: rest, grip, abduction or adduction.
- **Debounce (n)**: an action fires only after the same gesture is predicted in `n` windows in a row (n = 3), so
  one wrong window can never click.

The earliest an action can fire after a gesture starts is therefore:

```
window + (n - 1) x hop
200 ms window, 100 ms hop, n = 3:  200 + 2 x 100 = 400 ms   (before)
300 ms window, 150 ms hop, n = 3:  300 + 2 x 150 = 600 ms   (now)
```

![](figures/10_window_timing.png)

The window is a trade-off: a longer window gives each decision more signal, so it is steadier and makes fewer
mistakes, but the model reacts later.

## 2. What we did

1. **Matched the band's sampling rate first.** The TAVE band samples at 1000 Hz; the dataset at 2000 Hz. The data
   is now resampled to 1000 Hz before training (`resample_to: 1000`). This cost no accuracy (0.741 at 1000 Hz vs
   0.742 at 2000 Hz, 200 ms windows), so all comparisons below are at 1000 Hz.
2. **Window sweep.** `scripts/window_sweep.py` retrains and re-tests the full three-action model for windows of
   100, 150, 200, 300 and 400 ms (hop = half the window, n = 3). The script was extended to report false
   clicks per minute and the reaction time, not only accuracy.
3. **Close comparison of 200 ms and 300 ms**, including other debounce values (n = 1, 2, 3) and the gesture
   calibration step, with `src.training.train_actions` and `scripts/gesture_calibration_eval.py`.
4. **Fair quick-gesture measure.** "Quick gesture caught" means a squeeze with about 0.5 s of signal. Before,
   it was defined as 4 windows, which is 0.5 s with 200 ms windows but 0.75 s with 300 ms windows and would have
   flattered the longer window. It is now computed from time (`brief_windows_for` in `src/evaluation/events.py`).
5. **Switched to 300 ms**, retrained, updated the figures and documents, and checked the live predictor.

**How everything was tested (same for every setting):** leave-people-out, 5 rounds. In each round 32 people
train the model and 8 other people test it (80% / 20%), so every person is tested once by a model that never
saw them. Repetition 0 of each test person is only used for their relaxed-hand calibration; repetitions 1-4 are
scored.

## 3. Results

### 3.1 Window sweep (n = 3)

![](figures/09_window_length.png)

| Window | Hop | Acts at | Accuracy | Rest | Grip | Abduction | Adduction | False clicks / min (relaxed) |
|---|---|---|---|---|---|---|---|---|
| 100 ms | 50 ms | 200 ms | 0.734 | 0.849 | 0.789 | 0.639 | 0.657 | 17.2 |
| 150 ms | 75 ms | 300 ms | 0.735 | 0.840 | 0.803 | 0.631 | 0.668 | 12.8 |
| 200 ms (before) | 100 ms | 400 ms | 0.741 | 0.860 | 0.804 | 0.630 | 0.669 | 9.5 |
| **300 ms (now)** | **150 ms** | **600 ms** | **0.756** | **0.864** | **0.826** | **0.640** | **0.695** | **5.6** |
| 400 ms | 200 ms | 800 ms | 0.757 | 0.854 | 0.824 | 0.653 | 0.695 | 5.2 |

What it shows:
- **Accuracy hardly depends on the window** (0.73 to 0.76). The limit is the gestures themselves: on 4 sensors,
  abduction (spread fingers) and adduction (fingers together) look alike, and more signal does not fix that.
- **False clicks depend on it a lot** (17.2 down to 5.2 per minute). Longer windows give steadier decisions, and
  three windows in a row cover more time, so a short burst of noise cannot fire.
- **400 ms is not worth it**: almost no gain over 300 ms (5.2 vs 5.6 false clicks) for another 0.2 s of delay.

### 3.2 200 ms vs 300 ms in detail

![](figures/11_old_vs_new_window.png)

Three-action model, 1000 Hz, people never seen in training, no gesture calibration:

| Setting | Acts at | Accuracy | False clicks / min | Quick 0.5 s squeeze caught (grip / abd / add) | Whole hold fired (grip / abd / add) | Wrong-gesture actions per hold (grip / abd / add) |
|---|---|---|---|---|---|---|
| 200 ms, n = 3 (before) | 400 ms | 0.741 | 9.5 | 0.78 / 0.60 / 0.58 | 0.89 / 0.84 / 0.91 | 0.54 / 1.16 / 0.89 |
| 300 ms, n = 1 | 300 ms | 0.756 | 19.4 | 0.85 / 0.69 / 0.77 | 0.94 / 0.90 / 0.96 | 0.95 / 1.77 / 1.74 |
| 300 ms, n = 2 | 450 ms | 0.756 | 11.4 | 0.80 / 0.60 / 0.62 | 0.91 / 0.87 / 0.94 | 0.58 / 1.26 / 0.94 |
| **300 ms, n = 3 (now)** | **600 ms** | **0.756** | **5.6** | **0 / 0 / 0** | **0.90 / 0.84 / 0.93** | **0.32 / 0.89 / 0.56** |

With the 30 s gesture calibration step (personal model mixed in with weight 0.5):

| Setting | Accuracy | False clicks / min | Recall (grip / abd / add) |
|---|---|---|---|
| 200 ms, n = 3 (before) | 0.832 | 4.7 | 0.92 / 0.77 / 0.72 |
| 300 ms, n = 2 | 0.842 | 5.9 | 0.92 / 0.78 / 0.74 |
| **300 ms, n = 3 (now)** | **0.842** | **3.3** | **0.92 / 0.78 / 0.74** |

Other measurements:

| | 200 ms | 300 ms |
|---|---|---|
| Live time per decision (development laptop, one core) | median 8.3 ms, max 10.6 ms | median 8.4 ms, max 11.9 ms |
| Time available per decision (the hop) | 100 ms | 150 ms |
| Decisions per second | 10 | about 6.7 |
| Windows in the training data | 31,200 | 20,000 |
| Model file | 93 MB | 57 MB |

## 4. Why we changed from 200 ms to 300 ms

1. **False clicks matter most for a mouse.** A click the user did not make is worse than a click that comes a
   little late. 300 ms cuts false clicks while the hand is relaxed by about 40% (9.5 to 5.6 per minute; 4.7 to
   3.3 with gesture calibration).
2. **Fewer wrong actions during a gesture.** While holding a gesture, wrong-gesture actions drop for all three
   gestures (for example abduction 1.16 to 0.89 per hold, grip 0.54 to 0.32).
3. **Slightly better recognition.** Accuracy 0.741 to 0.756, with grip 0.804 to 0.826 and adduction 0.669 to
   0.695.
4. **No extra cost on the computer.** Each decision still takes about 8 ms, and there is more time available
   per decision (150 ms instead of 100 ms). The model file is smaller (57 MB instead of 93 MB).
5. **300 ms is the sweet spot of the sweep.** Going further to 400 ms adds 0.2 s of delay for almost no gain.

### Why not 300 ms with n = 2 (faster)?

It acts at 450 ms, close to the old 400 ms, but gives 11.4 false clicks per minute: more than the old 200 ms
setting (9.5). It is worse on the thing that matters most, so it is not a better compromise.

## 5. The cost, and what it means for the app

- **An action fires about 0.6 s after the gesture starts** instead of 0.4 s.
- **A gesture must be held about 0.6-0.7 s.** A very quick squeeze (0.5 s) is too short and is ignored; that
  is why "quick squeeze caught" is 0 at 300 ms with n = 3. Users should be told to "squeeze and hold briefly"
  (the app's tutorial or calibration screen is a good place).
- Long holds are unaffected: a held gesture fires in 84-93% of holds, the same as before.
- The app team can change n (`debounce_windows` in `GesturePredictor`) **without retraining**: n = 2 reacts at
  0.45 s with more false clicks. The window itself is fixed in the trained model.

## 6. What changed in the repository

| File | Change |
|---|---|
| `configs/actions_mendeley.yaml` | `window_ms: 300`, `hop_ms: 150` (and `resample_to: 1000` for the band) |
| `configs/own_band.yaml` | same window and hop, so a model trained on band recordings matches |
| `results/action_model.joblib` | retrained with 300 ms windows (the 200 ms model is kept as `action_model_200ms.joblib`, not in git) |
| `scripts/window_sweep.py` | also reports false clicks per minute and reaction time |
| `src/evaluation/events.py` | `brief_windows_for`: quick-gesture measure defined by time (0.5 s), not by a window count |
| `src/training/train_actions.py`, `scripts/gesture_calibration_eval.py` | use that measure; the calibration test accepts `--debounce` |
| `scripts/make_figures.py`, `docs/figures/` | new figure 9 (window length); figures 4, 5, 7, 8 redrawn for 300 ms |
| `docs/results_mendeley.md`, `README.md`, `src/serving/gesture_predictor.py` | numbers and notes updated |

The saved model file contains its own settings, so the live predictor uses 300 ms windows automatically; the
app does not need to know the window length.

## 7. How to reproduce or change it

```
python -m scripts.window_sweep --config configs/actions_mendeley.yaml
python -m src.training.train_actions --config configs/actions_mendeley.yaml
python -m scripts.gesture_calibration_eval --config configs/actions_mendeley.yaml --debounce 3
python -m scripts.make_figures
```

To try another window, change `window_ms` and `hop_ms` (keep the hop at half the window) in
`configs/actions_mendeley.yaml` and retrain. The sweep takes about 20 minutes; training about 5.

## 8. Limits

- Measured on lab data (gel electrodes, people holding gestures steadily). With the band's dry sensors the false
  clicks will likely be higher, and the best window may differ: repeat the sweep on band recordings.
- "Acts at" is computed from the settings, not measured on the band; the real delay adds the band's transmission
  time and the app's handling.
- Users' natural squeeze length has not been measured. If people click faster than 0.6 s, n = 2 or the 200 ms
  model may feel better despite more false clicks; a short user test with the band should decide.
