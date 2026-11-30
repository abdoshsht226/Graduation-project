"""Train on ALL gestures in the config's gesture_map and rank them, to choose the final gesture set.

    python -m scripts.select_gestures --config configs/datasets/mendeley_4ch.yaml

Remember: TAVE moves the cursor with wrist motion, so prefer gestures that do NOT move the wrist
(grip, finger abduction/adduction) for clicks and mode switches.
"""
import argparse
import yaml

from src.evaluation.confusion import most_confused_pairs
from src.evaluation.gesture_set_selection import select_gesture_library
from src.evaluation.metrics import per_class_recall
from src.features.emg_features import extract_features
from src.pipeline import build_xy
from src.training.train import cross_subject_eval

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--min_recall", type=float, default=0.90)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    names = {int(v): k for k, v in cfg["gesture_map"].items()}
    X, y, g = build_xy(cfg)
    accs, yt, yp = cross_subject_eval(extract_features(X), y, g)
    rec = per_class_recall(yt, yp)
    print("recall per gesture (people not seen in training):")
    for c, r in sorted(rec.items(), key=lambda kv: -kv[1]):
        print(f"  {names.get(int(c), c):20s} {r:.3f}")
    print("most confused pairs (share of the first gesture predicted as the second):")
    for v, x, z in most_confused_pairs(yt, yp, 8, names):
        print(f"  {x:18s} -> {z:18s} {v:.2f}")
    print("usable gestures (recall >= %.2f):" % a.min_recall,
          [names[i] for i in select_gesture_library(rec, a.min_recall)])
