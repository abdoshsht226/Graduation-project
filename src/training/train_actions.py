"""Train the action model, evaluate it on people not seen in training, save it.

    python -m src.training.train_actions --config configs/actions_mendeley.yaml

Config keys: classes (name -> id), features (v1|v2), normalize (rest|none), model (rf|lda|hgb),
class_weight (e.g. balanced_subsample, for rf), output.
The saved file holds the model, its class ids, the config and the feature settings. If
`normalize: rest` was used, the app must record a few seconds of REST from the user (the
calibration step) and normalize with src.features.emg_features_v2.calibration_stats/apply_calibration.
"""
import argparse
import os

import joblib
import numpy as np
import yaml

from src.evaluation.confusion import confusion_table, most_confused_pairs
from src.evaluation.events import event_report
from src.evaluation.false_activation import false_activation_rate
from src.evaluation.metrics import per_class_recall
from src.models.rest_rejection import apply_rejection
from src.training.experiment import evaluate_holdout_proba, load_features, model_factory


def run(cfg):
    names = {v: k for k, v in cfg["classes"].items()}
    rest = cfg.get("rest_label", 0)
    factory = model_factory(cfg)
    F, y, groups, reps = load_features(cfg)
    yt, P, classes, gt, rt = evaluate_holdout_proba(F, y, groups, reps, factory)
    yp = apply_rejection(P, 0.0, rest, classes)                  # plain argmax
    cm, labels = confusion_table(yt, yp, names)
    rec = per_class_recall(yt, yp)
    print(f"people: {len(set(groups))}  windows: {len(y)}  features: {cfg.get('features', 'v1')}"
          f"  normalize: {cfg.get('normalize', 'none')}  model: {cfg.get('model', 'rf')}"
          f"  class_weight: {cfg.get('class_weight')}")
    print("accuracy on held-out people (repetitions 1-4):", round(float(np.mean(yt == yp)), 3))
    print("recall per gesture:", {names[int(k)]: round(v, 3) for k, v in rec.items()})
    print("confusion (rows = true):", labels)
    print(np.round(cm, 2))
    print("most confused (share of first predicted as second):",
          [(round(v, 2), a, b) for v, a, b in most_confused_pairs(yt, yp, 3, names)])
    print("false activation rate (rest windows predicted as a gesture):",
          round(false_activation_rate(yt, yp, rest), 3))
    print(f"\nwhat the user would experience (hop {cfg['hop_ms']} ms). thr = minimum confidence to fire a "
          "gesture (below it: rest); n = windows in a row before it fires:")
    for thr in (0.0, 0.6, 0.7, 0.8):
        ev = event_report(yt, apply_rejection(P, thr, rest, classes), gt, rt, cfg["hop_ms"], rest_label=rest)
        for n, r in ev.items():
            hit = {names[g]: round(v, 2) for g, v in r["hit_rate"].items()}
            wrong = {names[g]: round(v, 2) for g, v in r["wrong_events"].items()}
            print(f"  thr={thr:.1f} n={n}: wrong events at rest {r['false_per_min']:5.1f}/min | "
                  f"fired at least once {hit} | other-gesture events per hold {wrong}")
    model = factory().fit(F, y)
    out = cfg.get("output")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        joblib.dump({"model": model, "classes": model.classes_, "cfg": cfg,
                     "features": cfg.get("features", "v1"), "normalize": cfg.get("normalize")}, out)
        print("saved:", out)
    return model, rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(yaml.safe_load(open(ap.parse_args().config)))
