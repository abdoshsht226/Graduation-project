import os
import tempfile
import numpy as np
from scipy.io import savemat
from src.datasets.mendeley import GESTURES, REP_START_S, MendeleyDataset

FS = 100   # small fake sampling rate keeps the fake sessions tiny (640 s * 100 Hz = 64000 samples)


def _fake_session():
    """Every gesture's 6 s slot holds the constant (gesture id + 1); everything else is 0."""
    data = np.zeros((640 * FS, 4))
    for rep0 in REP_START_S:
        for g in range(10):
            a = (rep0 + g * 10) * FS
            data[a:a + 6 * FS, :] = g + 1
    return data


def _make_root(root, fmt):
    folder = os.path.join(root, "sEMG-dataset", "filtered", fmt)
    os.makedirs(folder)
    for sid in [1, 2]:
        path = os.path.join(folder, f"{sid}_filtered.{fmt}")
        if fmt == "mat":
            savemat(path, {"data": _fake_session(), "fs": np.array([[FS]], dtype=np.uint16)})
        else:
            np.savetxt(path, _fake_session(), delimiter=",")


def _cfg(root, fmt, **kw):
    return {"root": root, "variant": "filtered", "format": fmt, "fs": FS, "n_channels": 4, **kw}


def test_mat_slicing_matches_the_procedure():
    with tempfile.TemporaryDirectory() as root:
        _make_root(root, "mat")
        recs = MendeleyDataset(_cfg(root, "mat")).load()
        assert len(recs) == 2 * 10 * 5                                 # 2 people x 10 gestures x 5 reps
        assert all(r.signal.shape == (4 * FS, 4) and r.fs == FS for r in recs)   # default segment 1-5 s
        assert all(np.allclose(r.signal, r.labels + 1) for r in recs)   # each segment sits inside its own gesture
        assert {r.subject_id for r in recs} == {"1", "2"}
        assert GESTURES[5] == "grip" and GESTURES[6] == "abduction"


def test_gesture_map_selects_and_renumbers_and_csv_works():
    with tempfile.TemporaryDirectory() as root:
        _make_root(root, "csv")
        recs = MendeleyDataset(_cfg(root, "csv", gesture_map={"rest": 0, "grip": 1})).load()
        assert len(recs) == 2 * 2 * 5 and {r.labels for r in recs} == {0, 1}
        assert all(np.allclose(r.signal, 1 if r.labels == 0 else 6) for r in recs)   # rest slot = 1, grip slot = 6


def test_extra_rest_adds_relaxed_segments_with_separate_rep_ids():
    with tempfile.TemporaryDirectory() as root:
        _make_root(root, "mat")
        recs = MendeleyDataset(_cfg(root, "mat", gesture_map={"rest": 0, "grip": 1}, extra_rest=True)).load()
        extra = [r for r in recs if r.meta.get("extra")]
        # per person: 8 post-gesture rests per cycle (abduction and supination slots are skipped) x 5 cycles
        # + 4 breaks between cycles = 44
        assert len(extra) == 2 * 44 and len(recs) == 2 * (10 + 44)
        assert all(r.labels == 0 and r.meta["rep"] >= 10 and np.all(r.signal == 0) for r in extra)
