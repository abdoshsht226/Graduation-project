# Presentation notes: TAVE machine-learning part

Deck: `docs/TAVE_ML_Presentation.pptx` (16 slides, about 12 minutes). Speaker notes are inside the deck, under
each slide.

## Where every figure and number comes from

| Slide | Figure used | Numbers and their source |
|---|---|---|
| 1. Title | none | none |
| 2. Where my part fits | none (drawn) | Roles: README.md, docs/interface_contract.md |
| 3. Training data | docs/figures/01_raw_emg.png | 40 people, 4 sensors, 10 gestures, 2000 samples/s, 6 s holds, 5 repetitions: README.md, src/datasets/mendeley.py |
| 4. Pipeline | none (drawn) | 20-450 Hz, 50 Hz notch, 1000 Hz, 300 ms / 150 ms, 52 features, relaxed-hand calibration, 200 trees, 3 windows (~0.6 s): configs/actions_long_grip.yaml, docs/window_length.md, src/models/classical.py |
| 5. Honest testing | none (drawn) | 5 rounds, 32 train / 8 test: src/training/splits.py, docs/window_length.md section 2 |
| 6. First design | docs/figures/04_confusion_three_actions.png | 0.76 accuracy, 0.84 with calibration, 31%: docs/long_grip_scroll.md (Why; Result 1), docs/results_mendeley.md |
| 7. Window size | docs/figures/09_window_length.png | 9.5 -> 5.6 false clicks/min, 0.741 -> 0.756, 0.4 -> 0.6 s: docs/window_length.md section 3 |
| 8. What did not work | 14_model_comparison.png (from the git stash, "accuracy experiments") | 13 models 0.71-0.77, Extra Trees 0.765, CNN 0.735, augmentation 0.653 -> 0.718 under a sensor change, decision rules 8.3 -> 6.8 false actions/min: docs/model_comparison.md and docs/decision_and_augmentation.md in the stash (`git stash show -p --include-untracked stash@{0}`) |
| 9. Key decision | none (drawn) | Gesture mapping, 1.5 s threshold: docs/long_grip_scroll.md (Why) |
| 10. Results | docs/figures/12_long_grip_scroll.png | 0.76 -> 0.90, 0.95 calibrated, spread recall 0.64 -> 0.91: docs/long_grip_scroll.md Result 1 |
| 11. Playback fixes | docs/figures/13_grip_fixes.png | 91% -> 16% accidental right clicks: docs/long_grip_scroll.md Results 3 and 4, results/long_grip_eval_fix2.json |
| 12. User experience | none (table) | 0.7/min, 96%, 78%, 11%, 97%, 16%; timing 1.45 / 2.05 / 2.5 s: docs/long_grip_scroll.md Result 4, docs/figures/14_safe_version.png, results/long_grip_eval_fix2.json (gesture calibration 0.5, scroll after 1.5 s, rules "plain" and "block+spread5") |
| 13. Delivered | none (drawn) | 92 / 57 / 15 MB: GitHub releases model-v1, model-v2, model-v3; ~8 ms per decision: docs/window_length.md section 3.2; 33 tests: `pytest` on accuracy-improvements |
| 14. Challenges | none (drawn) | Repeats numbers from slides 3, 7, 8, 10, 11; CNN leak 0.89 -> 0.77: docs/model_comparison.md in the stash |
| 15. Future plan | none (drawn) | Still-open limits: docs/long_grip_scroll.md (Limits); band format and pipeline: docs/band_matching.md; faster-release option: docs/long_grip_scroll.md (`release_windows`) |
| 16. Conclusion | none | Repeats slides 5, 10, 11, 13 |

Note on slide 12: "Before the fixes" is the same model with the plain decision rule; "Final" is the safe version
(release block + spread fingers confirmed over 5 windows). The 16% includes right clicks that happen before the
grip starts (an artefact of the recordings, about half of them).

## Six questions the committee is likely to ask

**1. Why not deep learning?**
I tested it: a 1D convolutional network on the raw signal reached 0.735, below the Random Forest's 0.756, on the
same test. With only 40 people there is not enough data for a network to learn better features than the 52 I
designed. It is worth trying again with band recordings from many more users.

**2. Will this accuracy hold on the real band?**
Probably not fully at first: the dataset uses gel sensors in a lab, the band uses dry sensors. Three things are
built for this: the model works at the band's 1000 samples per second, every session starts with a relaxed-hand
calibration, and the 30-second gesture calibration adapts to each user (0.90 -> 0.95). The real answer needs band
recordings, and the recording format and training pipeline for them are ready.

**3. How do you know the results are not overfitted?**
Every number is measured on people the model never saw: 5 rounds, 32 people train, 8 others test. A test person's
calibration uses only their first repetition, and accuracy is measured on the other four. When one experiment
accidentally reused models across rounds, the result jumped to an impossible 0.89; I found the leak, fixed it, and
added a check that stops the script if a test person appears in training.

**4. Why remove a gesture instead of improving the model?**
Thirteen different models all stopped between 0.71 and 0.77, and the confusion matrix showed why: 31% of spread
finger windows were read as fingers together. With four sensors those two gestures produce almost the same
signal, so no model can separate them reliably. Changing the gesture set removed the problem and gained 14 points.

**5. Why is the click slow, and why 300 ms windows?**
The window sweep showed a trade-off: 300 ms gives about 40% fewer false clicks than 200 ms for 0.2 s more
delay. The left click is sent when the fist opens, because only then do we know it was not a scroll. For a mouse,
a click that is a little late is better than a click the user did not make. A faster-release option exists if
users prefer speed.

**6. Why a Random Forest, and what are the 52 features?**
For each of the 4 sensors, 13 numbers: signal strength (MAV, RMS, log RMS), how busy the signal is (waveform
length, zero crossings, slope changes), its share of the total activity (the pattern across the forearm), and its
frequency content (mean and median frequency, power in 4 bands). A Random Forest handles such features well with
little data, needs no GPU, takes about 8 ms per decision, and was as good as or better than every other model
tested.
