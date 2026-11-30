# Results on the Mendeley dataset (4 channels, 40 people)

Measured with the code in this repository on the real data. Setup for all numbers below:
4-channel sEMG, filtered files, 2000 Hz, band-passed 20-450 Hz; seconds 1-5 of each 6 s held gesture;
windows of 200 ms with a 100 ms hop; richer features (`v2`); per-person calibration with the person's own
rest signal (repetition 0); Random Forest; leave-people-out evaluation (5 folds, every test person is
unseen in training); tested on repetitions 1-4.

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
