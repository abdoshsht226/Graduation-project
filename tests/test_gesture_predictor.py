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
