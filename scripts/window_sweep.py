"""Accuracy versus window length: the price of reacting faster.

    python -m scripts.window_sweep --config configs/actions_mendeley.yaml

For each window length it evaluates on people not seen in training (same features, normalization,
sampling rate and model as in the config) and prints accuracy, recall per gesture, the window
false-activation rate, false events per minute at rest and the earliest time a gesture can fire.
The hop is half the window (at least 50 ms). With n windows in a row needed (debounce), a gesture fires
at the earliest window + (n - 1) x hop after it starts. Keep the table for the report.
"""
import argparse
import copy

import numpy as np
import yaml

from src.evaluation.events import event_report
from src.evaluation.false_activation import false_activation_rate
from src.evaluation.metrics import per_class_recall
from src.training.experiment import evaluate_holdout_full, load_features, model_factory

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--windows", default="100,150,200,300,400", help="window lengths in ms, comma separated")
    ap.add_argument("--debounce", type=int, default=3)
    a = ap.parse_args()
    base = yaml.safe_load(open(a.config))
    names = {v: k for k, v in base["classes"].items()}
    rest = base.get("rest_label", 0)
    n = a.debounce
    for w in [int(x) for x in a.windows.split(",")]:
        cfg = copy.deepcopy(base)
        cfg["window_ms"], cfg["hop_ms"] = w, max(w // 2, 50)
        F, y, g, reps = load_features(cfg)
        yt, yp, gt, rt = evaluate_holdout_full(F, y, g, reps, model_factory(cfg))
        rec = {names[int(k)]: round(v, 3) for k, v in per_class_recall(yt, yp).items()}
        fa = false_activation_rate(yt, yp, rest)
        ev = event_report(yt, yp, gt, rt, cfg["hop_ms"], debounce_list=(n,), rest_label=rest,
                          extra_rep_from=10 if cfg.get("extra_rest") else 10 ** 9)[n]
        delay = w + (n - 1) * cfg["hop_ms"]
        print(f"window {w:4d} ms, hop {cfg['hop_ms']:3d} ms | earliest fire {delay:4d} ms | accuracy {np.mean(yt == yp):.3f}"
              f" | false activation {fa:.3f} | n={n}: false events/min at rest {ev['false_per_min']:.1f}"
              f" | recall {rec}", flush=True)
