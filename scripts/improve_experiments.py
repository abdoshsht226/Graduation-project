"""Try to make gestures more separable: richer features, per-person rest calibration, other models.

    python -m scripts.improve_experiments --config configs/datasets/mendeley_4ch.yaml
    python -m scripts.improve_experiments --config configs/datasets/mendeley_4ch.yaml --models lda,rf,hgb

Every variant is evaluated the same way: leave-subjects-out, tested only on repetitions 1-4 of the
held-out people (repetition 0's rest is the calibration data, so it is never tested).
Columns: acc = accuracy, macro = mean recall over gestures, rest = recall of rest (low = random
clicks), min = recall of the worst gesture.
"""
import argparse

import numpy as np
import yaml

from src.evaluation.gesture_set_selection import select_gesture_library
from src.evaluation.metrics import per_class_recall
from src.features.emg_features import extract_features
from src.features.emg_features_v2 import extract_features_v2, normalize_by_rest
from src.models.classical import make_hgb, make_lda, make_random_forest
from src.pipeline import build_xy_meta
from src.training.splits import leave_subjects_out_splits

MODELS = {"lda": make_lda, "rf": make_random_forest, "hgb": make_hgb}


def evaluate(F, y, groups, reps, factory, n_splits=5):
    yt, yp = [], []
    for tr, te in leave_subjects_out_splits(groups, n_splits):
        te = te[reps[te] >= 1]
        model = factory().fit(F[tr], y[tr])
        yt.append(y[te]), yp.append(model.predict(F[te]))
    return np.concatenate(yt), np.concatenate(yp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", default="lda,rf")
    ap.add_argument("--min_recall", type=float, default=0.85)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    rest = cfg.get("rest_label", 0)
    gmap = cfg.get("gesture_map") or {}
    names = {int(v): k for k, v in gmap.items()}
    X, y, g, reps = build_xy_meta(cfg)
    fs = cfg.get("fs", 2000)
    print(f"{len(set(g))} people, {len(y)} windows of {cfg['window_ms']} ms")
    feats = {"v1": extract_features(X), "v2": extract_features_v2(X, fs)}
    results = []
    for fname, F in feats.items():
        for norm in ["none", "rest"]:
            Fn = F if norm == "none" else normalize_by_rest(F, y, g, reps, rest)
            for mname in a.models.split(","):
                yt, yp = evaluate(Fn, y, g, reps, MODELS[mname])
                rec = per_class_recall(yt, yp)
                results.append({"features": fname, "norm": norm, "model": mname,
                                "acc": float(np.mean(yt == yp)), "macro": float(np.mean(list(rec.values()))),
                                "rest": rec.get(rest, float("nan")), "min": min(rec.values()), "recall": rec})
                r = results[-1]
                print(f"  done {fname} norm={norm} model={mname}: acc {r['acc']:.3f} macro {r['macro']:.3f}")
    results.sort(key=lambda r: -r["macro"])
    print("\nfeatures  norm  model |   acc  macro   rest    min")
    for r in results:
        print(f"{r['features']:8s}  {r['norm']:4s}  {r['model']:5s} | {r['acc']:.3f}  {r['macro']:.3f}  {r['rest']:.3f}  {r['min']:.3f}")
    best = results[0]
    print(f"\nBest: features={best['features']} norm={best['norm']} model={best['model']}. Recall per gesture:")
    for c, v in sorted(best["recall"].items(), key=lambda kv: -kv[1]):
        print(f"  {names.get(int(c), c):18s} {v:.3f}")
    print(f"usable gestures (recall >= {a.min_recall}):",
          [names.get(i, i) for i in select_gesture_library(best["recall"], a.min_recall, rest)])
