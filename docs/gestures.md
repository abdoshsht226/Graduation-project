# Gestures: names, ids and where they live in the code

The model never sees a gesture *name*: it learns numbers (ids). This page explains which hand movement each
name and id means, how the code picks and renumbers the gestures, and how they change between model versions.

## The gestures of model-v3 (the current release)

| Hand movement | Name in the repo | Id in the model | Id in the dataset | Mouse action (decided by the app) |
|---|---|---|---|---|
| Relaxed hand | `rest` | 0 | 0 | nothing |
| Fist (close the hand) | `grip` | 1 | 5 | released within 1.5 s: **left click** (sent when the fist opens); held 1.5 s or more: **scroll** while held |
| Spread the fingers apart | `abduction` | 2 | 6 | **right click** |

**Naming.** The repo uses the dataset's anatomical names:
- **abduction** = moving the fingers *away* from the middle of the hand = **spread fingers**;
- **adduction** = moving the fingers *together* = **fingers together**.

They are easy to mix up when reading the code. Model-v3 uses abduction only.

![](figures/01_raw_emg.png)

*Figure 01: two seconds of the 4 sensors for rest, grip, abduction (spread) and adduction (together). Each gesture
changes how strong each sensor is; spread and together look alike, which is why model-v3 dropped adduction.*

## All 10 gestures of the Mendeley dataset

The dataset records 10 gestures in a fixed order. `src/datasets/mendeley.py` lists them in that order:

```python
GESTURES = ["rest", "extension", "flexion", "ulnar_deviation", "radial_deviation",
            "grip", "abduction", "adduction", "supination", "pronation"]
REP_START_S = [4, 138, 272, 406, 540]
SLOT_S = 10
```

The files have no labels: a gesture is known **by its position in the 640 s session**. Each of the 5 cycles
starts at `REP_START_S`, and gesture number `g` (its index in `GESTURES`) has a 10 s slot. The gesture is held for
the first 6 s of the slot. The loader cuts seconds 1–5 of each hold:

```python
a = int(round((rep0 + g * SLOT_S + seg0) * fs))     # rep0 = cycle start, g = gesture index, seg0 = 1.0 s
b = int(round((rep0 + g * SLOT_S + seg1) * fs))     # seg1 = 5.0 s
recs.append(Recording(data[a:b].astype(np.float32), gmap[name], sid, fs, {"rep": rep, "gesture": name, ...}))
```

| Index | Name | Movement | Used? | Why |
|---|---|---|---|---|
| 0 | rest | relaxed hand | yes | always needed (no action) |
| 1 | extension | bend the wrist up | no | moves the wrist, which moves the cursor |
| 2 | flexion | bend the wrist down | no | moves the wrist |
| 3 | ulnar_deviation | wrist sideways, little-finger side | no | moves the wrist |
| 4 | radial_deviation | wrist sideways, thumb side | no | moves the wrist |
| 5 | grip | fist | **yes** | left click / scroll |
| 6 | abduction | spread fingers | **yes** | right click |
| 7 | adduction | fingers together | v1 / v2 only | confused with abduction (31%) |
| 8 | supination | turn the palm up | no | rotates the forearm |
| 9 | pronation | turn the palm down | no | rotates the forearm |

Extension and flexion were recognized best (recall 0.92 among all 10), but they move the wrist. Ranking:
`python -m scripts.select_gestures --config configs/datasets/mendeley_4ch.yaml` (figure 02).

## How a config picks and renumbers gestures: `gesture_map` and `classes`

Every training config has two keys:

```yaml
gesture_map: {rest: 0, grip: 1, abduction: 2}   # which dataset gestures to load, and the new id of each
classes: {rest: 0, grip: 1, abduction: 2}       # id -> name, used in the events and the reports
```

- `gesture_map` **selects** gestures (any name not listed is skipped) and **renumbers** them: grip is 5 in the
  dataset but 1 in the model. The loader checks every name against `GESTURES`:

  ```python
  gmap = {k.lower(): int(v) for k, v in c.get("gesture_map", {g: i for i, g in enumerate(GESTURES)}).items()}
  unknown = set(gmap) - set(GESTURES)
  if unknown:
      raise ValueError(f"Unknown gesture keys {sorted(unknown)}; valid: {GESTURES}")
  ```

- `classes` turns ids back into names. The saved model file keeps the config, so the live predictor knows them:
  `self.names = {int(v): k for k, v in cfg["classes"].items()}`.
- Id **0 is always rest** (`rest_label: 0`). Calibration, false-event counting and the debounce all rely on it.

## Gesture sets in each config and model version

| Config | gesture_map | Used for |
|---|---|---|
| `actions_long_grip.yaml` | rest 0, grip 1, abduction 2 | **model-v3** (current) |
| `actions_mendeley.yaml` | rest 0, grip 1, abduction 2, adduction 3 | model-v1 and model-v2 (grip = left click, abduction = right click, adduction = scroll) |
| `click_only_mendeley.yaml` (+ `_xrest`) | rest 0, grip 1 | fallback: one click only |
| `three_grip_abduction.yaml` (+ `_xrest`) | rest 0, grip 1, abduction 2 | gesture-set comparison |
| `three_grip_adduction.yaml` | rest 0, grip 1, adduction 2 | gesture-set comparison |
| `datasets/mendeley_4ch.yaml` | all 10, ids 0–9 | ranking all gestures |
| `own_band.yaml` | rest 0, grip 1, abduction 2, adduction 3 | training on band recordings |

Accuracy of the sets (unseen people): rest + grip 0.942, rest + grip + abduction 0.890, rest + grip + adduction
0.839, all four 0.741 (200 ms windows); model-v3 0.901 (300 ms, 1000 Hz). See `docs/results_mendeley.md` and
`docs/long_grip_scroll.md`.

## What the app receives

`GesturePredictor.push` sends an event each time the active gesture **changes**, including back to rest
(example values):

```python
{"gesture_id": 1, "gesture": "grip",      "confidence": 0.81, "timestamp_ms": 5300}   # fist closed
{"gesture_id": 0, "gesture": "rest",      "confidence": 0.77, "timestamp_ms": 5900}   # fist opened
{"gesture_id": 2, "gesture": "abduction", "confidence": 0.84, "timestamp_ms": 9100}   # spread fingers
```

The model does not know about clicks. The app turns these events into actions with model-v3's rule:
- grip → rest within 1.5 s: left click at the rest event;
- grip still active after 1.5 s: scroll until the rest event;
- abduction: right click.

The predictor's safe settings use the ids too:
- `confirm_windows={2: 5}`: abduction must last 5 windows;
- `release_block={"gesture": 2, "after": 1, ...}`: ignore abduction around a grip.

## Older and helper files

- `configs/gestures.yaml` and `configs/action_map.yaml` hold the **first 4-gesture example** (rest, grip,
  abduction, adduction, with `press` / `hold` behaviours). The early `ActionEngine` and its tests use them.
  model-v3 does not: the app team maps model-v3's events.
- `docs/interface_contract.md` and `docs/recording_protocol.md` describe ids 0–3 (with adduction). For
  recordings meant for model-v3, record rest 0, grip 1 and abduction 2. Also record short squeezes and long holds
  of the fist, since the dataset has no real quick clicks. If adduction is not recorded, remove it from
  `own_band.yaml`'s `gesture_map` and `classes`.
- Synthetic data (`configs/datasets/synthetic.yaml`) has nameless gestures 0–3 (0 = rest), only for tests.
