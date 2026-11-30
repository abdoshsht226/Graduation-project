"""Own band recordings (docs/recording_protocol.md): loader, personal-model training, live prediction."""
import os
import tempfile

import numpy as np
import pytest

from src.datasets.own_data import OwnDataset
from src.serving.gesture_predictor import GesturePredictor
from src.training.train_actions import run

FS = 1000
GAIN = {0: [0.05] * 4, 1: [1.0, 0.8, 0.2, 0.2], 2: [0.2, 0.2, 1.0, 0.8], 3: [0.8, 0.2, 0.2, 1.0]}


def _signal(rng, g, n):
    return rng.normal(size=(n, 4)) * np.array(GAIN[g])


def _session(rng, holds=5):
    """Protocol: rest 5 s, then for each gesture `holds` x (2 s hold, 2 s rest)."""
    parts = [(0, 5 * FS)] + [(g, 2 * FS) if k % 2 == 0 else (0, 2 * FS)
                             for g in (1, 2, 3) for k in range(2 * holds)]
    sig = np.concatenate([_signal(rng, g, n) for g, n in parts])
    lab = np.concatenate([np.full(n, g) for g, n in parts])
    return sig, lab


def _write(path, sig, lab, fs=FS):
    t = np.arange(len(sig)) * 1000.0 / fs
    data = np.column_stack([t, sig, lab])
    np.savetxt(path, data, delimiter=",", header="t_ms,ch0,ch1,ch2,ch3,gesture_id", comments="",
               fmt=["%.1f"] + ["%.5f"] * 4 + ["%d"])


def _cfg(root, **kw):
    return {"name": "own", "root": root, "fs": FS, "n_channels": 4, "session_bandpass": {"low": 20, "high": 450},
            "trim_ms": 300, "window_ms": 200, "hop_ms": 100, "rest_label": 0,
            "classes": {"rest": 0, "grip": 1, "abduction": 2, "adduction": 3},
            "features": "v2", "normalize": "rest", "model": "rf", "class_weight": "balanced_subsample", **kw}


def test_loader_cuts_prompts_into_trimmed_segments_with_repetitions():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        for s in (1, 2):
            _write(os.path.join(d, f"subject-A_session-{s}.csv"), *_session(rng, holds=2))
        recs = OwnDataset(_cfg(d)).load()
        first = recs[0]
        assert first.labels == 0 and first.meta["rep"] == 0 and first.meta["session"] == 1
        assert len(first.signal) == 5 * FS - 2 * 300                     # 5 s rest minus 0.3 s at both ends
        grips = [r for r in recs if r.labels == 1]
        assert [r.meta["rep"] for r in grips] == [0, 1, 2, 3]            # counted across sessions
        assert all(len(r.signal) == 2 * FS - 600 for r in grips)
        with pytest.raises(ValueError, match="timestamps say about 1000 Hz"):
            OwnDataset(_cfg(d, fs=2000)).load()


def test_personal_model_trains_on_one_person_and_runs_live():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        _write(os.path.join(d, "subject-A_session-1.csv"), *_session(rng, holds=5))
        out = os.path.join(d, "model.joblib")
        _, rec = run(_cfg(d, output=out))                                # one person: evaluated on held-out repetitions
        assert min(rec.values()) > 0.8, rec
        p = GesturePredictor.from_file(out, fs=FS)
    p.calibrate(_signal(rng, 0, 4 * FS))
    stream = np.concatenate([_signal(rng, 0, 2 * FS), _signal(rng, 2, 2 * FS), _signal(rng, 0, 2 * FS)])
    events = []
    for i in range(0, len(stream), 20):
        events += p.push(stream[i:i + 20])
    assert [e["gesture"] for e in events] == ["abduction", "rest"], events
