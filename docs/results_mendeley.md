# Results on the Mendeley dataset (4 channels, 40 people)

Measured with the code in this repository on the real data. Setup for all numbers below:
4-channel sEMG, filtered files, 2000 Hz, band-passed 20-450 Hz (the three-action model is then resampled
to 1000 Hz, the TAVE band's rate, and has a 50 Hz hum filter); seconds 1-5 of each 6 s held gesture;
windows of 200 ms with a 100 ms hop, except the shipped three-action model, which uses 300 ms windows with a
150 ms hop (see Window length); richer features (`v2`); per-person calibration with the person's own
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
| ![](figures/09_window_length.png) | 9. Window length: accuracy, false actions and speed |
| ![](figures/10_window_timing.png) | 10. How the window sets the reaction time (200 vs 300 ms) |
| ![](figures/11_old_vs_new_window.png) | 11. Old vs new: 200 ms vs 300 ms windows |
| ![](figures/12_long_grip_scroll.png) | 12. Scroll = holding the fist: two gestures, accuracy 0.90 (docs/long_grip_scroll.md) |
| ![](figures/13_grip_fixes.png) | 13. Fixing the start and end of a grip: the release block |
| ![](figures/14_safe_version.png) | 14. The safe version: confusion, recall / precision / F1, user experience, timing |

## How to read the numbers

- **Recall** = of the windows that truly were gesture X, the share predicted as X.
- **Window false activation** = share of rest windows predicted as a gesture.
- **Events** replay the predictions through the debouncer used in real time. A gesture fires after it is
  predicted `n` windows in a row. With 200 ms windows, `n = 1, 2, 3` means roughly 200, 300, 400 ms at the
  earliest (one window plus `n - 1` hops of 100 ms); with the shipped 300 ms windows, 300, 450, 600 ms.
  These delays are estimates from the settings, not measurements.
- **Quick gesture caught** = chance that a squeeze with about 0.5 s of signal fires the right action.
- **Wrong events at rest** = events fired per minute while the hand is relaxed (false clicks per minute).
- **Fired at least once** = share of held gestures in which the correct action fired.
- **Other-gesture events per hold** = wrong actions fired on average while a gesture was held.

## Gesture sets compared

| Set | Accuracy | Rest | Grip | Abduction | Adduction | Window false activation |
|---|---|---|---|---|---|---|
| rest + grip | 0.942 | 0.964 | 0.920 | - | - | 3.6% |
| rest + grip + abduction | 0.890 | 0.922 | 0.842 | 0.905 | - | 7.8% |
| rest + grip + adduction | 0.839 | 0.863 | 0.830 | - | 0.826 | 13.7% |
| rest + grip + abduction + adduction | 0.741 | 0.860 | 0.804 | 0.630 | 0.669 | 14.0% |
| same, shipped model (300 ms windows) | 0.756 | 0.864 | 0.826 | 0.640 | 0.695 | 13.6% |

The first three rows are at 2000 Hz with 200 ms windows; the last two are at 1000 Hz with the 50 Hz filter.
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

**rest + grip + abduction + adduction (the three-action plan: left click, right click, scroll; shipped model:
1000 Hz, 300 ms windows, 150 ms hop)**

| n | Acts at | Wrong events at rest | Quick ~0.5 s gesture caught (grip / abd / add) | Whole hold fired (grip / abd / add) | Other-gesture events per hold (grip / abd / add) |
|---|---|---|---|---|---|
| 1 | 300 ms | 19.4 / min | 0.85 / 0.69 / 0.77 | 0.94 / 0.90 / 0.96 | 0.95 / 1.77 / 1.74 |
| 2 | 450 ms | 11.4 / min | 0.80 / 0.60 / 0.62 | 0.91 / 0.87 / 0.94 | 0.58 / 1.26 / 0.94 |
| **3 (default)** | **600 ms** | **5.6 / min** | **0 / 0 / 0** | **0.90 / 0.84 / 0.93** | **0.32 / 0.89 / 0.56** |

For comparison, the previous 200 ms model at n = 3 acted at 400 ms with 9.5 false events per minute and caught
0.78 / 0.60 / 0.58 of quick squeezes. The 300 ms model at n = 3 has about 40% fewer false events, but an action
fires at the earliest 0.6 s after the gesture starts, so **a 0.5 s squeeze is too short: users must hold each
gesture about 0.6-0.7 s**. n = 2 with 300 ms acts at 450 ms but has more false events (11.4) than the 200 ms
model at n = 3, so it is not a better compromise. The app team can still change n (`debounce_windows`)
without retraining.

Lowering `rest_weight` does not help this set: it adds false events and barely changes detection, because the
main error is abduction vs adduction, not gesture vs rest. Use `rest_weight: 1.0`. Expect grip to work well, and
spread / together fingers to be swapped fairly often (31% of abduction windows read as adduction).

## Short gesture calibration for a new user

`python -m scripts.gesture_calibration_eval --config configs/actions_mendeley.yaml`. For each held-out person,
repetition 0 (relaxed hand plus one 4 s hold of each gesture, about 16 s in total) trains a small personal
model, mixed with the main model (`weight`). Tested on repetitions 1-4 of the same person; the main model
never saw that person. Shipped model (1000 Hz, 300 ms windows), n = 3:

| weight | Accuracy | Recall (grip / abd / add) | False events / min at rest | Other-gesture events per hold (grip / abd / add) |
|---|---|---|---|---|
| 0 (main model only) | 0.756 | 0.83 / 0.64 / 0.69 | 5.6 | 0.32 / 0.89 / 0.56 |
| 0.3 | 0.816 | 0.89 / 0.72 / 0.75 | 3.8 | 0.18 / 0.72 / 0.49 |
| **0.5 (default)** | **0.842** | **0.92 / 0.78 / 0.74** | **3.3** | **0.12 / 0.61 / 0.51** |
| 0.7 | 0.836 | 0.92 / 0.81 / 0.69 | 3.1 | 0.11 / 0.49 / 0.54 |
| 1 (personal model only) | 0.818 | 0.90 / 0.81 / 0.64 | 3.5 | 0.14 / 0.52 / 0.70 |

With n = 2 (acts at 450 ms) and weight 0.5: accuracy 0.842, 5.9 false events per minute, quick 0.5 s squeeze
caught 0.90 / 0.74 / 0.68.

About 16 s of calibration cuts false events by about 40% and makes grip reliable (92% of grip windows).
Abduction vs adduction confusion remains the main weakness. Mixing both models is better than either alone.
The app should offer this step (`GesturePredictor.calibrate_gestures`); it is also the main way to adapt to
the band (see `docs/band_matching.md`).

The 50 Hz hum filter (`notch_hz: 50`, added for the dry sensors) barely changes the lab results: accuracy
0.742 instead of 0.743, false events at n = 3 10.3 instead of 9.4 per minute (both at 2000 Hz).

Resampling to the band's 1000 Hz does not cost accuracy either: 0.741 at 1000 Hz vs 0.742 at 2000 Hz (both
with the 50 Hz filter), 9.5 vs 10.3 false events per minute at n = 3, same gesture calibration result (0.832); all with 200 ms windows.

## Window length (how much signal per decision)

Full write-up of the comparison and the decision: `docs/window_length.md`.

`python -m scripts.window_sweep --config configs/actions_mendeley.yaml`. Three-action model at 1000 Hz, the hop
is half the window, n = 3 (three windows in a row before acting). "Acts at" is the earliest time an action can
fire after the gesture starts: window + 2 hops.

| Window | Hop | Acts at | Accuracy | Rest | Grip | Abduction | Adduction | False events / min at rest |
|---|---|---|---|---|---|---|---|---|
| 100 ms | 50 ms | 200 ms | 0.734 | 0.849 | 0.789 | 0.639 | 0.657 | 17.2 |
| 150 ms | 75 ms | 300 ms | 0.735 | 0.840 | 0.803 | 0.631 | 0.668 | 12.8 |
| 200 ms (previous) | 100 ms | 400 ms | 0.741 | 0.860 | 0.804 | 0.630 | 0.669 | 9.5 |
| **300 ms (used)** | **150 ms** | **600 ms** | **0.756** | **0.864** | **0.826** | **0.640** | **0.695** | **5.6** |
| 400 ms | 200 ms | 800 ms | 0.757 | 0.854 | 0.824 | 0.653 | 0.695 | 5.2 |

A longer window barely changes accuracy (0.73 to 0.76): the gestures themselves, mainly abduction vs adduction,
are the limit, not the amount of signal. False events per minute fall a lot, because each decision is steadier
and waiting three windows takes longer, so a short burst of noise cannot fire. The price is speed: above about
0.5 s a click starts to feel late. **300 ms is now used** (`window_ms: 300`, `hop_ms: 150`): about 40% fewer
false clicks than 200 ms, accuracy 0.756, at the cost of actions 0.2 s later (0.6 s after the gesture starts).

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
