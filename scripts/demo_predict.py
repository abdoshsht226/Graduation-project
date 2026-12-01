"""Play back a real Mendeley recording as if it were the band streaming live, and print the gesture events
the app would receive. Shows the full live path: calibration -> filter -> features -> model -> events.

    python -m scripts.demo_predict --person 3
    python -m scripts.demo_predict --person 3 --gesture-calibration

Uses one person's session: the rest slot of cycle 1 for calibration, then cycle 2 from the grip slot to
the end of the adduction slot (grip 6 s held, abduction 10 s held, adduction 6 s held, rest in between).
Note: results/action_model.joblib was trained on all 40 people, so this person was seen in training and the
playback is more optimistic than a new user. It checks that the live code works, not how accurate it is.
"""
import argparse
import os

import numpy as np

from src.datasets.mendeley import GESTURES, REP_START_S, SLOT_S, _read_session
from src.preprocessing.filters import resample
from src.realtime.stream_sim import replay
from src.serving.gesture_predictor import GesturePredictor


def expected(t_s, start_s):
    """True gesture at time t_s (seconds from the start of the playback)."""
    abs_t = start_s + t_s
    rep0 = max(r for r in REP_START_S if r <= abs_t)
    g = int((abs_t - rep0) // SLOT_S)
    held = 10 if GESTURES[g] in ("abduction", "supination") else 6
    return GESTURES[g] if (abs_t - rep0 - g * SLOT_S) < held else "rest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", type=int, default=3)
    ap.add_argument("--model", default="results/action_model.joblib")
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--gesture-calibration", action="store_true",
                    help="also calibrate with one 4 s hold of each gesture from cycle 1")
    a = ap.parse_args()

    p = GesturePredictor.from_file(a.model, debounce_windows=a.debounce)
    c = p.cfg
    path = os.path.join(c["root"], "sEMG-dataset", c.get("variant", "filtered"), c.get("format", "mat"),
                        f"{a.person}_{c.get('variant', 'filtered')}.{c.get('format', 'mat')}")
    data, fs = _read_session(path, c.get("format", "mat"), c)
    data = data[:, c.get("channels", list(range(p.n_channels)))]
    if fs != p.fs:                         # the dataset is 2000 Hz; play it at the model's (the band's) rate
        data, fs = resample(data, fs, p.fs), p.fs

    cal0 = REP_START_S[0] + 1                                  # rest slot of cycle 1, seconds 1-5
    p.calibrate(data[int(cal0 * fs):int((cal0 + 4) * fs)])
    if a.gesture_calibration:
        names = {v: k for k, v in c["classes"].items()}
        ex = {}
        for gid, name in names.items():
            if gid != p.rest:
                t0 = REP_START_S[0] + GESTURES.index(name) * SLOT_S + 1
                ex[gid] = data[int(t0 * fs):int((t0 + 4) * fs)]
        p.calibrate_gestures(ex)
    start = REP_START_S[1] + GESTURES.index("grip") * SLOT_S - 2   # 2 s of rest before grip
    end = REP_START_S[1] + (GESTURES.index("adduction") + 1) * SLOT_S
    print(f"person {a.person}: calibrated on 4 s of rest, playing {end - start} s in 20 ms chunks\n")
    print("  time  | event sent to the app          | true gesture at that moment")
    for chunk in replay(data[int(start * fs):int(end * fs)], fs, chunk_ms=20):
        for e in p.push(chunk):
            t = e["timestamp_ms"] / 1000
            print(f"  {t:5.1f}s | {e['gesture']:<10} (id {e['gesture_id']}, conf {e['confidence']:.2f}) | {expected(t, start)}")


if __name__ == "__main__":
    main()
