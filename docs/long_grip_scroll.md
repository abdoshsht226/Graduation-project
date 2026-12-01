# Scroll by holding the fist: two gestures instead of three

Branch `accuracy-improvements`. Config: `configs/actions_long_grip.yaml`. Test: `scripts/long_grip_eval.py`.

## Why

Every model we tried (13, including a neural network) stayed below 0.77 accuracy with the three gestures grip /
spread fingers / fingers together. The reason is the signal: on 4 sensors, spread fingers (abduction) and fingers
together (adduction) look almost the same, and 31% of spread-finger windows were read as fingers-together.
So the fix is not a better model but a better gesture set: **drop fingers-together** and get scroll from the grip.

| Action | Before | Now |
|---|---|---|
| Left click | grip | **short grip** (released within 1.5 s) |
| Right click | spread fingers (abduction) | spread fingers (abduction) |
| Scroll | fingers together (adduction), held | **grip held longer than 1.5 s**, until it is released |

The model now only predicts rest / grip / spread fingers. Short versus long is decided **in the app**, from how
long the grip lasts (the model's events already give the start and end time of each gesture).

## Result 1: the model itself

Same test as all other results: 40 people, 300 ms windows at 1000 Hz, 5 rounds of 32 people training and 8
never-seen people testing, 3 windows in a row before acting.

![](figures/12_long_grip_scroll.png)

| | Before (3 gestures) | **Now (2 gestures)** |
|---|---|---|
| Accuracy | 0.756 | **0.901** |
| Recall rest / grip / spread | 0.86 / 0.83 / 0.64 | **0.93 / 0.87 / 0.91** |
| False actions per minute, hand relaxed | 5.6 | **3.2** |
| Wrong-gesture actions per hold (grip / spread) | 0.32 / 0.89 | **0.22 / 0.09** |
| **With the 30 s gesture calibration:** accuracy | 0.842 | **0.945** |
| With gesture calibration: false actions per minute | 3.3 | **1.6** |

Spread fingers go from the weakest gesture (0.64) to one of the best (0.91), because the gesture it was confused
with is gone.

## Result 2: does short = click, long = scroll work?

`scripts/long_grip_eval.py` plays back real recordings of the never-seen people, window by window like the live
predictor, and applies the app rule:
- grip becomes active and ends before the threshold -> left click (at release)
- grip stays active up to the threshold -> scroll from then on, until grip ends (no click)
- spread fingers become active -> right click

Test material: relaxed hand (10 s), a real long grip hold (6 s), **short grips** (the first 1.0 s or 1.5 s after
the prompt of a real grip hold, followed by relaxed hand; because the person needs a moment to react, that is
about 0.5 s or 1 s of actual fist), and a real spread-fingers hold. With gesture calibration, n = 3:

| Grip held this long becomes scroll | 0.6 s | 0.8 s | 1.0 s | **1.5 s** |
|---|---|---|---|---|
| Long grip -> scroll | 0.99 | 0.98 | 0.98 | **0.96** |
| Long grip -> also a click (wrong) | 0.03 | 0.06 | 0.07 | **0.09** |
| Short grip (~1 s fist) -> exactly one click | 0.10 | 0.24 | 0.32 | **0.78** |
| Short grip (~1 s fist) -> scroll (wrong) | 0.78 | 0.64 | 0.56 | **0.11** |
| Short grip (~1 s fist) -> nothing | 0.12 | 0.12 | 0.12 | **0.12** |
| Very short grip (~0.5 s fist) -> click | 0.12 | 0.41 | 0.51 | **0.56** (0.42 nothing) |
| Spread fingers -> right click | 0.98 | 0.98 | 0.98 | **0.98** |
| Spread fingers -> also a grip action (wrong) | 0.14 | 0.14 | 0.14 | 0.14 |
| False actions per minute, relaxed hand | 1.1 | 1.1 | 1.1 | 1.1 |
| Scroll starts after the prompt | 1.6 s | 1.8 s | 2.0 s | 2.5 s |

**Recommended threshold: 1.5 s.** The model reports a grip only after about 0.6 s (one 300 ms window plus two
150 ms hops), so a click-length squeeze already looks almost 1 s long to the app. A threshold below 1.5 s turns
most normal clicks into scrolls.

Without gesture calibration (1.5 s threshold): long grip -> scroll 0.91, short grip -> click 0.62, false actions
1.8 per minute. Waiting 2 windows instead of 3 (n = 2) catches a few more very short squeezes but doubles the
false actions and makes long grips click by mistake 24% of the time, so n = 3 stays.

**Correction: this first table missed one error.** It did not count right clicks during and after a grip. A later
run did, and found that releasing a long grip is followed by a right click 91% of the time (next section).

## Result 3: what goes wrong at the start and end of a grip, and the fixes

Looking at the model's decision every 0.15 s (r = rest, g = grip, a = spread fingers) showed two problems:

```
start of a hold:   rrraggaagg   rrrrggaaaa   rrrraaaaaa      the CLOSING fist is often read as spread fingers
end of a hold:     ggggggggggggaaaagarrrrrr                  the OPENING hand is read as spread fingers
```

1. **The model never saw a fist closing.** Training uses seconds 1-5 of each hold (the steady part), so the
   0.2-0.5 s ramp at the start is unknown and often looks like spread fingers. A flicker there can split one grip
   into two (a click before the scroll) and makes the grip length the app measures jitter: the same 1.5 s of grip
   signal is seen as anything from 0.45 s to 1.65 s.
2. **Opening the hand uses the same finger muscles as spreading the fingers.** So after every grip the model
   briefly says "spread fingers", and the app fires a right click.

(After the hold, some people show "spread fingers" for the whole 4 s until the next prompt, which in this dataset
is spread fingers: they are getting ready for it. To keep that out of the result, the long-grip playback stops
1.5 s after the hold.)

Three fixes were tested on the same playback (`scripts/long_grip_eval.py`), with gesture calibration, scroll after
1.5 s:
- **Teach the closing fist**: train from 0.75 s or 0.5 s after the prompt instead of 1.0 s.
- **Steady grip**: once a window says grip, grip is kept while its probability stays at or above 0.3.
- **Release block**: while a grip is active, for 1 s after it ends, and in its first 0.6 s, "spread fingers" is
  not taken as a gesture (an opening or closing hand is not a right click).

![](figures/13_grip_fixes.png)

| | No fix (before) | Train from 0.5 s | Steady grip | **Release block** | Steady + block |
|---|---|---|---|---|---|
| Long grip -> scroll | 0.96 | 0.97 | 0.99 | **0.96** | 0.99 |
| Long grip -> right click when the fist opens | 0.91 | 0.93 | 0.84 | **0.23** | 0.19 |
| Long grip -> also a left click | 0.07 | 0.10 | 0.06 | **0.07** | 0.06 |
| ~1 s squeeze -> exactly one click | 0.78 | 0.72 | 0.74 | **0.78** | 0.76 |
| ~1 s squeeze -> scroll (wrong) | 0.11 | 0.17 | 0.17 | **0.11** | 0.16 |
| ~1 s squeeze -> nothing | 0.12 | 0.10 | 0.08 | **0.12** | 0.08 |
| Spread fingers -> right click | 0.98 | 0.99 | 0.98 | **0.98** | 0.98 |
| Spread fingers -> also a grip action | 0.14 | 0.19 | 0.23 | **0.14** | 0.23 |
| False actions per minute, relaxed hand | 1.1 | 1.9 | 1.4 | **1.1** | 1.4 |

("Train from 0.5 s" is shown with no rule; with steady + block it reaches 0.68 clicks and 0.25 scrolls for a ~1 s
squeeze, also worse than training from 1.0 s.)

- **Teaching the closing fist makes things worse.** The half second after the prompt often still contains the
  person's reaction time, so the model learns that weak activity is "grip", and grips look longer than they are.
- **The steady-grip rule** reaches a few more scrolls but adds more mistakes elsewhere.
- **The release block is the clear winner**: right clicks when the fist opens drop from 91% to 23%, and nothing
  else gets worse. It is a rule on the model's decisions, so no retraining is needed.

## Result 4: fixing the remaining weaknesses

After the release block, three weaknesses were left: about 1 in 10 short squeezes became scroll, clicks were
slow, and about 1 in 4 long grips still produced a right click. Tested next (same playback, gesture calibration,
scroll after 1.5 s):
- **Longer release block** (1.5 s instead of 1 s after the grip ends).
- **Faster release**: report the return to rest after 1 or 2 windows instead of 3 (`release_windows`). The app
  measures shorter, truer grip lengths, so short squeezes stay below the scroll threshold, and clicks come sooner.
- **Confirm spread fingers**: spread fingers must be seen 5 windows in a row (instead of 3) before a right click
  (`confirm_windows`), so a closing fist that looks like spread fingers for a moment does not right-click.
- **Opening hand = rest**: the second after each 6 s hold added to the training data as rest
  (`release_rest: [6.2, 7.2]`, option of the Mendeley loader).

**Where the remaining right clicks came from.** The time of every right click during the long-grip playback,
counted from the grip prompt: about half came **before** the prompt (the hand relaxing from the dataset's previous
gesture, an artefact of the playback, not of the grip), most of the rest in the **first 1.7 s** (the closing fist),
and only 1-3 of 160 at the **release**. So the release itself was already solved by the block; what was left is
the closing fist, which is what the spread-fingers confirmation targets. The longer release block and the
opening-hand training changed almost nothing (right clicks stayed at 21-23%), so they are not used.

| (gesture calibration, scroll after 1.5 s) | Release block only | Block + release after 2 | Block + release after 1 | **Block + release after 2 + spread after 5** | + steady grip |
|---|---|---|---|---|---|
| ~1 s squeeze -> one click | 0.78 | 0.84 | 0.86 | **0.84** | 0.83 |
| ~1 s squeeze -> scroll (wrong) | 0.11 | 0.03 | 0.01 | **0.03** | 0.08 |
| ~1 s squeeze -> nothing | 0.12 | 0.12 | 0.12 | **0.12** | 0.08 |
| Click arrives, after the prompt | 2.05 s | 1.90 s | 1.75 s | **1.90 s** | 2.05 s |
| Long grip -> scroll | 0.96 | 0.95 | 0.94 | **0.95** | 0.99 |
| Long grip -> also a left click (wrong) | 0.07 | 0.13 | 0.17 | **0.13** | 0.07 |
| Long grip playback -> a right click (incl. the artefact) | 0.23 | 0.23 | 0.23 | **0.16** | 0.14 |
| Spread fingers -> right click | 0.98 | 0.98 | 0.98 | **0.97** | 0.97 |
| Spread fingers -> also a grip action (wrong) | 0.14 | 0.14 | 0.14 | **0.14** | 0.23 |
| Right click arrives, after the prompt | 1.15 s | 1.15 s | 1.15 s | **1.45 s** | 1.45 s |
| False actions per minute, relaxed hand | 1.1 | 1.3 | 1.4 | **0.8** | 0.9 |

**Recommended: release block + release after 2 windows + spread fingers after 5 windows.** Compared with the
release block alone: short squeezes that wrongly scrolled drop from 11% to 3%, clicks rise to 84% and arrive
0.15 s sooner, false actions fall to 0.8 per minute and right clicks during grips fall. The costs: a long grip
clicks by mistake more often (13% instead of 7%, a brief dip in the middle of a hold now looks like letting go),
and right clicks arrive 0.3 s later. Adding the steady-grip rule fixes the first cost but makes spread fingers
trigger grip actions more often (23%), so it is left out.

![](figures/14_safe_version.png)

The model's precision per gesture (no calibration): rest 0.88, grip 0.94, spread fingers 0.89; F1 0.90 for all
three. Grip has the highest precision: when the model says grip, it is right 94% of the time.

**Safe version (used by default):** release block + spread fingers confirmed over 5 windows. It only improves
things (false actions 1.1 -> 0.7 per minute, accidental right clicks 23% -> 16%); its one cost is a right click
0.3 s later. The faster release (2 windows) is an **option**: it fixes short squeezes that scroll by mistake
(11% -> 3%) but makes long grips click by mistake more often (7% -> 13%); switch it on only if users complain.

### Settings

In the live predictor (`src/serving/gesture_predictor.py`):

```python
p = GesturePredictor.from_file("long_grip_model.joblib", fs=1000, debounce_windows=3,
                               confirm_windows={2: 5},           # 2 = spread fingers
                               release_block={"gesture": 2, "after": 1, "start_s": 0.6, "end_s": 1.0})
# option, only if short clicks turn into scrolls too often:  release_windows=2
```

The release block runs **inside the predictor**, window by window, exactly as tested. (An earlier version of
this page suggested doing it in the app on the events. That does not work: if the app ignores a "spread
fingers" event, the predictor's state stays "spread fingers", and a real right click right after it would never be
reported.)

In the app, on the events the predictor sends: grip shorter than 1.5 s -> left click when it ends; grip lasting
1.5 s -> scroll until it ends; spread fingers -> right click.

**Recommended overall:** the model trained from 1.0 s as before (no opening-hand training), gesture
calibration, scroll after 1.5 s of grip, and the settings above.

## What it means for the user and the app

- **Left click**: squeeze the fist for about half a second to one second and let go. The click is sent when the
  fist is released, so it comes about 1-1.5 s after the squeeze starts. A very quick flick (well under half a
  second) is often not registered.
- **Scroll**: keep the fist closed; after about 1.5 s scrolling starts and follows the wrist until the fist opens.
- **Right click**: spread the fingers, as before. With the release block, opening the fist after a grip does not
  right-click; a right click comes about 0.3 s later than before because it must be confirmed.
- The 30 s gesture calibration is worth it: 0.90 -> 0.95 accuracy and half the false actions.

A simpler alternative for the app: **click at the start of every grip, and start scrolling if the grip is still
held after 1.5 s** (so a scroll begins with a click). Clicks then come as soon as the grip is recognized (about
0.6 s) and 88% of 1-second squeezes click, but every scroll also clicks wherever the pointer is. Which one is
better is a choice for the app team and a short test with users.

## Limits

- The short grips are made from the start of real 6 s holds followed by relaxed hand, not from real quick clicks.
  Real clicks may start faster and end sooner; this should be checked with band recordings.
- Lab data with gel sensors: numbers on the band's dry sensors will be lower until band data is used.
- The model file for this set is `results/long_grip_model.joblib` (trained on all 40 people). The released
  model-v2 still has three gestures; switching needs a new release and the app's short/long rule.

## How to reproduce

```
python -m src.training.train_actions --config configs/actions_long_grip.yaml
python -m scripts.gesture_calibration_eval --config configs/actions_long_grip.yaml
python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml --out results/long_grip_eval_s1.0.json
python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml --segment-start 0.5 --out results/long_grip_eval_s0.5.json
python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml --out results/long_grip_eval_fix2.json        # result 4
python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml --release-rest 6.2,7.2 --out results/long_grip_eval_fix_release.json
python -m scripts.make_figures            # figures 12 and 13
```
