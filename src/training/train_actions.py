"""Train the weekend model (rest + grip + scroll-mode gesture), evaluate across people, save it.

    python -m src.training.train_actions --config configs/actions_mendeley.yaml
"""
import argparse
import os

import joblib
import numpy as np
import yaml

from src.evaluation.confusion import confusion_table, most_confused_pairs
from src.evaluation.false_activation import false_activation_rate
from src.evaluation.metrics import per_class_recall
from src.features.emg_features import extract_features
from src.models.classical import make_random_forest
from src.pipeline import build_xy
from src.training.train import cross_subject_eval


def run(cfg):
    names = {v: k for k, v in cfg["classes"].items()}
    X, y, groups = build_xy(cfg)
    F = extract_features(X)
    accs, yt, yp = cross_subject_eval(F, y, groups)
    cm, labels = confusion_table(yt, yp, names)
    print(f"windows: {len(y)}  subjects: {len(set(groups))}")
    print("fold accuracy:", [round(a, 3) for a in accs], " mean:", round(float(np.mean(accs)), 3))
    print("recall per gesture:", {names[int(k)]: round(v, 3) for k, v in per_class_recall(yt, yp).items()})
    print("confusion (rows = true):", labels)
    print(np.round(cm, 2))
    print("most confused:", [(round(v, 2), a, b) for v, a, b in most_confused_pairs(yt, yp, 3)])
    print("false activation rate (rest windows predicted as a gesture):",
          round(false_activation_rate(yt, yp, cfg.get("rest_label", 0)), 3))
    model = make_random_forest().fit(F, y)
    out = cfg.get("output")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        joblib.dump({"model": model, "classes": model.classes_, "cfg": cfg}, out)
        print("saved:", out)
    return model, accs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(yaml.safe_load(open(ap.parse_args().config)))
