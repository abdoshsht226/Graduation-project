import os
import tempfile
import joblib
from src.training.train_actions import run


def test_train_actions_runs_and_saves_a_bundle():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "m.joblib")
        cfg = {"name": "synthetic", "fs": 2000, "n_channels": 4, "n_subjects": 8, "n_gestures": 4,
               "reps": 5, "duration_s": 2, "window_ms": 200, "hop_ms": 200, "rest_label": 0,
               "classes": {"rest": 0, "grip": 1, "abduction": 2, "adduction": 3},
               "features": "v2", "normalize": "rest", "model": "rf", "class_weight": "balanced_subsample",
               "output": out}
        model, rec = run(cfg)
        bundle = joblib.load(out)
        assert set(rec) == {0, 1, 2, 3} and bundle["features"] == "v2" and bundle["normalize"] == "rest"
        assert list(bundle["classes"]) == [0, 1, 2, 3]
