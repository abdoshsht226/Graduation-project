"""Accuracy versus window length: the price of reacting faster.

    python -m scripts.window_sweep --config configs/actions_mendeley.yaml

For each window length it evaluates on people not seen in training (same features, normalization
and model as in the config) and prints accuracy, recall per gesture and the false-activation rate.
A shorter window means a faster reaction (roughly: delay = window + hop + debounce) but usually
lower accuracy. Keep the table for the report.
"""
import argparse
import copy

import numpy as np
import yaml

from src.evaluation.false_activation import false_activation_rate
from src.evaluation.metrics import per_class_recall
from src.training.experiment import evaluate_holdout, load_features, model_factory

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--windows", default="100,150,200,300,400", help="window lengths in ms, comma separated")
    a = ap.parse_args()
    base = yaml.safe_load(open(a.config))
    names = {v: k for k, v in base["classes"].items()}
    for w in [int(x) for x in a.windows.split(",")]:
        cfg = copy.deepcopy(base)
        cfg["window_ms"], cfg["hop_ms"] = w, max(w // 2, 50)
        F, y, g, reps = load_features(cfg)
        yt, yp = evaluate_holdout(F, y, g, reps, model_factory(cfg))
        rec = {names[int(k)]: round(v, 3) for k, v in per_class_recall(yt, yp).items()}
        fa = false_activation_rate(yt, yp, cfg.get("rest_label", 0))
        print(f"window {w:4d} ms | accuracy {np.mean(yt == yp):.3f} | false activation {fa:.3f} | recall {rec}")
