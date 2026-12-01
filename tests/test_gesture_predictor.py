import os
import tempfile

import numpy as np
import pytest

from src.datasets import get_dataset
from src.serving.gesture_predictor import GesturePredictor
from src.training.train_actions import run

CFG = {"name": "synthetic", "fs": 2000, "n_channels": 4, "n_subjects": 8, "n_gestures": 4,
       "reps": 5, "duration_s": 2, "window_ms": 200, "hop_ms": 100, "rest_label": 0, "seed": 1,
       "classes": {"rest": 0, "grip": 1, "abduction": 2, "adduction": 3},
       "features": "v2", "normalize": "rest", "model": "rf", "session_bandpass": {"low": 20, "high": 450}}


def test_predictor_streams_gesture_changes_from_a_saved_model():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "m.joblib")
        run({**CFG, "output": out})
        p = GesturePredictor.from_file(out, fs=2000, debounce_windows=3)
    recs = get_dataset(CFG).load()
    one = {}
    for r in recs:
        if r.subject_id == recs[0].subject_id:
            one.setdefault(int(r.labels), []).append(r.signal)
    with pytest.raises(RuntimeError):
        p.push(one[0][0][:100])                                  # not calibrated yet
    p.calibrate(one[0][0])
    stream = np.concatenate([one[0][1], one[1][1], one[0][2]])   # rest, grip, rest (2 s each)
    events = []
    for i in range(0, len(stream), 40):                          # 20 ms chunks
        events += p.push(stream[i:i + 40])
    ids = [e["gesture_id"] for e in events]
    assert 1 in ids and ids[-1] == 0, events                      # grip seen, ends back at rest
    first_grip = next(e for e in events if e["gesture_id"] == 1)
    assert first_grip["gesture"] == "grip" and 2000 <= first_grip["timestamp_ms"] <= 3000
    with pytest.raises(ValueError):
        p.push(np.zeros((10, 3)))                                # wrong number of channels
    with pytest.raises(ValueError):
        GesturePredictor(p.model, p.model.classes_, p.cfg, fs=1000)   # wrong sampling rate


def test_band_rate_hum_filter_and_gesture_calibration():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "m.joblib")
        run({**CFG, "resample_to": 1000, "notch_hz": 50, "output": out})     # model at the "band's" rate
        with pytest.raises(ValueError, match="trained at 1000 Hz"):
            GesturePredictor.from_file(out, fs=2000)
        p = GesturePredictor.from_file(out, fs=1000)
    from src.preprocessing.filters import resample
    recs = get_dataset(CFG).load()
    one = {}
    for r in recs:
        if r.subject_id == recs[0].subject_id:
            one.setdefault(int(r.labels), []).append(resample(r.signal, 2000, 1000))
    p.calibrate(one[0][0])
    with pytest.raises(ValueError, match="gesture ids"):
        p.calibrate_gestures({1: one[1][0]})                                  # gestures 2 and 3 missing
    p.calibrate_gestures({g: one[g][:2] for g in (1, 2, 3)})                  # 2 holds of each gesture
    stream = np.concatenate([one[0][2], one[3][3], one[0][3]])
    events = []
    for i in range(0, len(stream), 20):
        events += p.push(stream[i:i + 20])
    assert [e["gesture"] for e in events] == ["adduction", "rest"], events


def test_saved_calibration_is_reused_and_tied_to_its_model():
    with tempfile.TemporaryDirectory() as d:
        out, out2 = os.path.join(d, "m.joblib"), os.path.join(d, "m2.joblib")
        run({**CFG, "output": out})
        run({**CFG, "seed": 2, "output": out2})                               # a different model
        recs = get_dataset(CFG).load()
        one = {}
        for r in recs:
            if r.subject_id == recs[0].subject_id:
                one.setdefault(int(r.labels), []).append(r.signal)
        p = GesturePredictor.from_file(out)
        with pytest.raises(RuntimeError):
            p.save_calibration(os.path.join(d, "x.joblib"))                   # nothing calibrated yet
        p.calibrate(one[0][0])
        p.calibrate_gestures({g: one[g][:2] for g in (1, 2, 3)})
        cal = os.path.join(d, "cal", "user-A.joblib")
        p.save_calibration(cal)

        q = GesturePredictor.from_file(out)                                   # next time the app starts
        info = q.load_calibration(cal)
        assert info["has_gesture_calibration"] and q.has_gesture_calibration
        q.calibrate(one[0][1])                                                # quick relaxed-hand step only
        stream = np.concatenate([one[0][2], one[2][3], one[0][3]])
        events = []
        for i in range(0, len(stream), 40):
            events += q.push(stream[i:i + 40])
        assert [e["gesture"] for e in events] == ["abduction", "rest"], events
        with pytest.raises(ValueError, match="different model"):
            GesturePredictor.from_file(out2).load_calibration(cal)


def test_release_and_confirm_windows_change_when_events_are_reported():
    import numpy as np
    from src.serving.gesture_predictor import GesturePredictor

    class Fixed:                                   # a 'model' that returns a scripted label per window
        def __init__(self, labels):
            self.labels, self.i = labels, 0
            self.classes_ = np.array([0, 1, 2])

        def predict_proba(self, F):
            P = np.zeros((len(F), 3))
            for r in range(len(F)):
                P[r, self.labels[min(self.i, len(self.labels) - 1)]] = 1
                self.i += 1
            return P

    cfg = {"fs": 1000, "n_channels": 2, "window_ms": 100, "hop_ms": 100, "classes": {"rest": 0, "grip": 1, "spread": 2},
           "features": "v1"}
    seq = [0] * 6 + [1] * 4 + [0] * 2 + [2] * 4 + [0] * 6       # grip, short return to rest, brief spread
    def run(**kw):
        p = GesturePredictor(Fixed(seq), [0, 1, 2], cfg, debounce_windows=3, **kw)
        ev = p.push(np.zeros((len(seq) * 100, 2)))
        return [e["gesture"] for e in ev]
    assert run() == ["grip", "spread", "rest"]
    assert run(release_windows=2) == ["grip", "rest", "spread", "rest"]
    assert run(release_windows=2, confirm_windows={2: 5}) == ["grip", "rest"]


def test_release_block_hides_spread_fingers_around_a_grip_but_not_later():
    import numpy as np
    from src.serving.gesture_predictor import GesturePredictor

    class Fixed:
        def __init__(self, labels):
            self.labels, self.i = labels, 0
            self.classes_ = np.array([0, 1, 2])

        def predict_proba(self, F):
            P = np.zeros((len(F), 3))
            for r in range(len(F)):
                P[r, self.labels[min(self.i, len(self.labels) - 1)]] = 1
                self.i += 1
            return P

    cfg = {"fs": 1000, "n_channels": 2, "window_ms": 100, "hop_ms": 100, "classes": {"rest": 0, "grip": 1, "spread": 2},
           "features": "v1"}
    # grip, then the opening hand looks like spread for 0.5 s, rest, and later a REAL spread
    seq = [0] * 6 + [1] * 8 + [2] * 5 + [0] * 15 + [2] * 6 + [0] * 4
    def run(**kw):
        p = GesturePredictor(Fixed(seq), [0, 1, 2], cfg, debounce_windows=3, **kw)
        return [(e["gesture"], e["timestamp_ms"]) for e in p.push(np.zeros((len(seq) * 100, 2)))]
    plain = [g for g, _ in run()]
    assert plain == ["grip", "spread", "rest", "spread", "rest"]          # the release fires a right click
    blocked = run(release_block={"gesture": 2, "after": 1, "start_s": 0.6, "end_s": 1.0})
    assert [g for g, _ in blocked] == ["grip", "rest", "spread", "rest"]  # release hidden, the real one kept
    assert blocked[2][1] > 3000
