# Results on the Mendeley dataset (4 channels, 40 people)

Measured with the code in this repository on the real data. Setup for all numbers below:
4-channel sEMG, filtered files, 2000 Hz, band-passed 20-450 Hz; seconds 1-5 of each 6 s held gesture;
windows of 200 ms with a 100 ms hop; richer features (`v2`); per-person calibration with the person's own
rest signal (repetition 0); Random Forest; leave-people-out evaluation (5 folds, every test person is
unseen in training); tested on repetitions 1-4.

## Figures

Made with `python -m scripts.make_figures` (saved in `docs/figures/`).

| | |
|---|---|
| ![](figures/01_raw_emg.png) | 1. The 4-channel signal for each gesture |
| ![](figures/02_gesture_ranking.png) | 2. All 10 gestures: why grip / abduction / adduction |
| ![](figures/03_gesture_sets.png) | 3. Gesture sets compared |
| ![](figures/04_confusion_three_actions.png) | 4. Confusion matrix, three actions |
| ![](figures/05_debounce_three_actions.png) | 5. Waiting longer (n): fewer false actions, more missed gestures |
| ![](figures/06_sensitivity_tradeoff.png) | 6. Sensitivity setting trade-off (click only) |
| ![](figures/07_gesture_calibration.png) | 7. Gesture calibration for a new user |
| ![](figures/08_live_playback.png) | 8. Live prediction on a played-back session |

## How to read the numbers

- **Recall** = of the windows that truly were gesture X, the share predicted as X.
- **Window false activation** = share of rest windows predicted as a gesture.
- **Events** replay the predictions through the debouncer used in real time. A gesture fires after it is
  predicted `n` windows in a row. `n = 1, 2, 3` means roughly 200, 300, 400 ms at the earliest (one 200 ms
  window plus `n - 1` hops of 100 ms). These delays are estimates from the settings, not measurements.
- **Wrong events at rest** = events fired per minute while the hand is relaxed (false clicks per minute).
- **Fired at least once** = share of held gestures in which the correct action fired.
- **Other-gesture events per hold** = wrong actions fired on average while a gesture was held.

## Gesture sets compared

| Set | Accuracy | Rest | Grip | Abduction | Adduction | Window false activation |
|---|---|---|---|---|---|---|
| rest + grip | 0.942 | 0.964 | 0.920 | - | - | 3.6% |
| rest + grip + abduction | 0.890 | 0.922 | 0.842 | 0.905 | - | 7.8% |
| rest + grip + adduction | 0.839 | 0.863 | 0.830 | - | 0.826 | 13.7% |
| rest + grip + abduction + adduction | 0.743 | 0.859 | 0.803 | 0.631 | 0.679 | 14.1% |

In the four-gesture set, 31% of abduction windows were predicted as adduction and 15% the other way round,
so those two gestures cannot be used together.

## Event level (what a user would experience)

**rest + grip (one click)**

| n | Wrong events at rest | Grip fired at least once | Other-gesture events per hold |
|---|---|---|---|
| 1 | 7.4 / min | 0.97 | 0.00 |
| 2 | 3.5 / min | 0.96 | 0.00 |
| 3 | 1.8 / min | 0.96 | 0.00 |

**rest + grip + abduction**

| n | Wrong events at rest | Grip / abduction fired at least once | Other-gesture events per hold (grip / abduction) |
|---|---|---|---|
| 1 | 15.6 / min | 0.95 / 0.97 | 0.76 / 0.48 |
| 2 | 8.3 / min | 0.92 / 0.97 | 0.47 / 0.22 |
| 3 | 4.2 / min | 0.91 / 0.97 | 0.32 / 0.14 |

**rest + grip + adduction**

| n | Wrong events at rest | Grip / adduction fired at least once | Other-gesture events per hold (grip / adduction) |
|---|---|---|---|
| 1 | 27.5 / min | 0.94 / 0.99 | 1.07 / 0.75 |
| 2 | 15.7 / min | 0.91 / 0.97 | 0.71 / 0.39 |
| 3 | 8.9 / min | 0.89 / 0.96 | 0.43 / 0.21 |

**rest + grip + abduction + adduction (the three-action plan: left click, right click, scroll)**

| n | Wrong events at rest | Quick ~0.5 s gesture caught (grip / abd / add) | Other-gesture events per hold (grip / abd / add) |
|---|---|---|---|
| 1 | 29.1 / min | 0.86 / 0.73 / 0.83 | 1.52 / 2.52 / 2.69 |
| 2 | 17.4 / min | 0.82 / 0.66 / 0.72 | 0.84 / 1.76 / 1.48 |
| 3 | 9.4 / min | 0.78 / 0.60 / 0.59 | 0.56 / 1.23 / 0.79 |

Lowering `rest_weight` does not help this set: it adds false events (15-26 per minute at n = 3) and barely
changes detection, because the main error is abduction vs adduction, not gesture vs rest. Use
`rest_weight: 1.0` and `n = 3`. Expect grip to work well, and spread / together fingers to be swapped
fairly often (31% of abduction windows read as adduction).

## Short gesture calibration for a new user

`python -m scripts.gesture_calibration_eval --config configs/actions_mendeley.yaml`. For each held-out person,
repetition 0 (relaxed hand plus one 4 s hold of each gesture, about 16 s in total) trains a small personal
model, mixed with the main model (`weight`). Tested on repetitions 1-4 of the same person; the main model
never saw that person. Three-action set, n = 3:

| weight | Accuracy | False events / min at rest | Quick gesture caught (grip / abd / add) | Other-gesture events per hold (grip / abd / add) |
|---|---|---|---|---|
| 0 (main model only) | 0.743 | 9.4 | 0.78 / 0.60 / 0.59 | 0.56 / 1.23 / 0.79 |
| 0.3 | 0.806 | 6.2 | 0.86 / 0.69 / 0.65 | 0.27 / 1.00 / 0.72 |
| **0.5 (default)** | **0.832** | **4.6** | **0.91 / 0.74 / 0.64** | **0.17 / 0.97 / 0.78** |
| 0.7 | 0.827 | 4.9 | 0.91 / 0.76 / 0.60 | 0.18 / 0.89 / 0.80 |
| 1 (personal model only) | 0.809 | 5.7 | 0.90 / 0.75 / 0.54 | 0.22 / 0.91 / 1.02 |

About 16 s of calibration halves the false events and makes grip reliable (91% of quick squeezes).
Abduction vs adduction confusion remains the main weakness. Mixing both models is better than either alone.
The app should offer this step (`GesturePredictor.calibrate_gestures`); it is also the main way to adapt to
the band (see `docs/band_matching.md`).

The 50 Hz hum filter (`notch_hz: 50`, added for the dry sensors) barely changes the lab results: accuracy
0.742 instead of 0.743, false events at n = 3 10.3 instead of 9.4 per minute.

## Extra rest data and the sensitivity setting

Adding many more relaxed-arm segments (`extra_rest: true`, `class_weight: balanced_subsample`) made the
models much more conservative. Overall accuracy rose to 0.95 (click only) and 0.92 (grip + abduction), but
that number is inflated: rest windows are about 85-90% of the test windows. Per gesture:

| Set | Rest recall | Grip recall | Abduction recall |
|---|---|---|---|
| rest + grip, extra rest | 0.990 | 0.329 | - |
| rest + grip + abduction, extra rest | 0.982 | 0.321 | 0.523 |

`rest_weight` (a sensitivity setting, see `src/models/rest_rejection.py`) scales the rest probability:
below 1 the model fires gestures more readily. `n` = windows in a row before a gesture fires (hop 100 ms).
"Quick squeeze caught" = chance that a ~0.5 s squeeze fires the right gesture; it is a fairer number than
"fired at least once during a 4 s hold", which gives about 40 chances. "Normal rest" = the rest segments of
the protocol; "long rest" = the extra breaks and pauses, where false events are much more frequent.

Click only (rest + grip), extra rest:

| rest_weight | n | False events / min (all rest) | normal rest | Quick squeeze caught | 4 s hold fired |
|---|---|---|---|---|---|
| 1.0 | 2 | 1.2 | 0.0 | 0.35 | 0.61 |
| 1.0 | 3 | 0.7 | 0.0 | 0.26 | 0.51 |
| 0.5 | 3 | 1.1 | 0.2 | 0.42 | 0.69 |
| 0.3 | 3 | 1.7 | 0.6 | 0.54 | 0.80 |
| 0.2 | 3 | 2.3 | 0.4 | 0.62 | 0.83 |
| 0.1 | 3 | 4.2 | 0.9 | 0.76 | 0.90 |

Grip + abduction, extra rest (quick squeeze caught: grip / abduction):

| rest_weight | n | False events / min (all rest) | normal rest | Quick squeeze caught | Other-gesture events per hold |
|---|---|---|---|---|---|
| 1.0 | 3 | 1.1 | 0.2 | 0.26 / 0.49 | 0.07 / 0.04 |
| 0.5 | 3 | 2.1 | 0.3 | 0.40 / 0.58 | 0.10 / 0.11 |
| 0.3 | 3 | 3.3 | 0.6 | 0.53 / 0.67 | 0.12 / 0.12 |
| 0.2 | 3 | 4.6 | 0.8 | 0.61 / 0.71 | 0.16 / 0.16 |

Reading: no setting gives both few false events and reliable quick clicks across people. With n = 3,
click only at rest_weight 0.3 catches about half of quick squeezes for under 2 false clicks per minute;
with two gestures the same setting costs about twice as many false events. For the same number of false
events, `n = 3` with a lower rest_weight catches more quick squeezes than `n = 2` (e.g. 0.3/n=3: 1.7 per min,
0.54 caught, against 0.5/n=2: 1.8 per min, 0.50 caught), at the cost of about 0.1 s more delay. The chosen value goes
in `configs/realtime.yaml` (`rest_weight`), which the live classifier now uses with the same rule.
Full output: `python -m src.training.train_actions --config configs/click_only_xrest_mendeley.yaml`.

## All ten gestures (ranking)

Best variant: richer features + rest calibration + Random Forest, accuracy 0.636 (the original setup,
basic features without calibration, reached 0.599).

extension 0.92, flexion 0.92, rest 0.75, ulnar deviation 0.68, radial deviation 0.64, grip 0.61,
supination 0.59, abduction 0.43, adduction 0.42, pronation 0.41.

Extension and flexion score best but are wrist movements. The wrist moves the cursor through the IMU, so
they cannot be used as action gestures. Among gestures that do not move the wrist, only grip and (in a
small set) abduction are usable.

## Conclusions

1. **Left click on grip works** on unseen people (recall 0.92, fired in 96% of grips), but even at the
   slowest setting there are about 2 false events per minute while the hand is relaxed. That is the main
   weakness to reduce.
2. A **second action** is possible with abduction (recall 0.91 in the three-gesture set) but it costs
   more false events (4-16 per minute depending on `n`) and some cross-firing between the two gestures.
3. **Abduction and adduction cannot both be used** with 4 channels, and adduction is a poor choice in any set.
4. The trade-off is clear: waiting for more windows in a row lowers false events but adds delay, which
   works against the goal of instant actions.

## Limits (important)

- Lab-grade equipment (BIOPAC, gel electrodes), not the TAVE band. These numbers do not transfer to the band.
- Held gestures, not quick onsets: the speed of reacting to a real quick squeeze is not measured here.
- The rest class is a relaxed arm only. In real use people move, type and reach, so false events will be
  higher than reported.
- Per-person calibration needs the app to record a few seconds of the user's relaxed arm.
- These are one dataset, one method (Random Forest on hand-made features) and 4 channels.
