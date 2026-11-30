import tempfile
import numpy as np
from src.features.emg_features_v2 import extract_features_v2, normalize_by_rest
from src.pipeline import build_xy_meta
from tests.test_mendeley_loader import _cfg, _make_root


def test_v2_features_shape_and_finite():
    X = np.random.randn(10, 400, 4).astype(np.float32)
    F = extract_features_v2(X, 2000)
    assert F.shape == (10, 4 * 13) and np.isfinite(F).all()


def test_rest_normalization_centres_each_persons_calibration_rest():
    rng = np.random.default_rng(0)
    groups = np.array(["A"] * 100 + ["B"] * 100, dtype=object)
    y = np.tile(np.r_[np.zeros(25, int), np.ones(25, int)], 4)
    reps = np.tile(np.r_[np.zeros(50, int), np.ones(50, int)], 2)
    F = rng.normal(size=(200, 6)) * 5 + np.where(groups == "A", 10.0, -3.0)[:, None]
    N = normalize_by_rest(F, y, groups, reps)
    for s in ["A", "B"]:
        calib = (groups == s) & (y == 0) & (reps == 0)
        assert np.allclose(N[calib].mean(axis=0), 0, atol=1e-6) and np.allclose(N[calib].std(axis=0), 1, atol=1e-3)


def test_build_xy_meta_returns_repetitions():
    with tempfile.TemporaryDirectory() as root:
        _make_root(root, "mat")
        cfg = _cfg(root, "mat", name="mendeley", channels=[0, 1, 2, 3], window_ms=200, hop_ms=200,
                   gesture_map={"rest": 0, "grip": 1})
        X, y, g, reps = build_xy_meta(cfg)
        assert len(X) == len(y) == len(g) == len(reps) and set(reps) == {0, 1, 2, 3, 4}
