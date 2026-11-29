"""synthetic EMG -> trained model -> streaming classifier -> action engine -> clicks / scroll."""
import numpy as np
import yaml
from src.datasets import get_dataset
from src.features.emg_features import extract_features
from src.models.classical import make_random_forest
from src.pipeline import build_xy
from src.realtime.fast_path import StreamingClassifier
from src.serving.action_engine import ActionEngine

CFG = {"name": "synthetic", "fs": 200, "n_channels": 4, "n_subjects": 8, "n_gestures": 3,
       "reps": 5, "window_ms": 200, "hop_ms": 50, "seed": 1}


def test_stream_to_actions():
    X, y, g = build_xy(CFG)
    model = make_random_forest().fit(extract_features(X), y)
    recs = get_dataset(CFG).load()
    one = {r.labels: r.signal for r in recs if r.subject_id == "S00"}      # one person's examples
    sig = np.concatenate([one[0][:200], one[1][:70], one[0][:200],         # rest, SHORT grip, rest
                          one[1][:300], one[0][:200],                      # LONG grip, rest
                          one[2][:300], one[0][:200]])                     # scroll gesture, rest
    sc = StreamingClassifier(model.predict_proba, extract_features, 200, 4, 200, 50,
                             confidence_threshold=0.5, classes=model.classes_)
    amap = yaml.safe_load(open("configs/action_map.yaml"))
    eng = ActionEngine(amap, {1: "grip", 2: "finger_abduction"}, long_press_ms=500, release_ms=100)
    acts = []
    for t, label, _ in sc.push_labels(sig):
        acts += [e["action"] for e in eng.update(label, t, imu_dy=1.0)]
    assert acts.count("left_click") == 1, acts
    assert acts.count("right_click") == 1, acts
    assert acts.count("scroll") >= 3, acts
