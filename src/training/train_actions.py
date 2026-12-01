"""Train the action model, evaluate it on people not seen in training, save it.

    python -m src.training.train_actions --config configs/actions_mendeley.yaml

Config keys: classes (name -> id), features (v1|v2), normalize (rest|none), model (rf|lda|hgb),
class_weight (e.g. balanced_subsample, for rf), evaluation (people|repetitions; automatic if left out),
output. For the band: python -m src.training.train_actions --config configs/own_band.yaml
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
from src.evaluation.events import brief_windows_for, event_report
from src.evaluation.false_activation import false_activation_rate
from src.evaluation.metrics import per_class_recall
from src.models.rest_rejection import apply_rejection
from src.training.experiment import evaluate_holdout_proba, evaluation_mode, load_features, model_factory


def run(cfg):
    names = {v: k for k, v in cfg["classes"].items()}
    rest = cfg.get("rest_label", 0)
    factory = model_factory(cfg)
    F, y, groups, reps = load_features(cfg)
    mode = evaluation_mode(cfg, groups)
    yt, P, classes, gt, rt = evaluate_holdout_proba(F, y, groups, reps, factory, mode=mode)
    yp = apply_rejection(P, 0.0, rest, classes)                  # plain argmax
    cm, labels = confusion_table(yt, yp, names)
    rec = per_class_recall(yt, yp)
    print(f"people: {len(set(groups))}  windows: {len(y)}  features: {cfg.get('features', 'v1')}"
          f"  normalize: {cfg.get('normalize', 'none')}  model: {cfg.get('model', 'rf')}"
          f"  class_weight: {cfg.get('class_weight')}")
    held_out = ("people not seen in training" if mode == "people"
                else "repetitions not seen in training (same person: a personal model)")
    print(f"accuracy on {held_out}:", round(float(np.mean(yt == yp)), 3))
    print("recall per gesture:", {names[int(k)]: round(v, 3) for k, v in rec.items()})
    print("confusion (rows = true):", labels)
    print(np.round(cm, 2))
    print("most confused (share of first predicted as second):",
          [(round(v, 2), a, b) for v, a, b in most_confused_pairs(yt, yp, 3, names)])
    print("false activation rate (rest windows predicted as a gesture):",
          round(false_activation_rate(yt, yp, rest), 3))
    print("\nTrade-off between missed gestures and false events. rest_weight < 1 favours gestures; "
          f"n = windows in a row before a gesture fires; hop {cfg['hop_ms']} ms. Roughly, a gesture fires "
          "no earlier than one window plus (n - 1) hops after it starts.")

    def f(x):
        return "  -" if np.isnan(x) else f"{x:5.1f}"

    for w in (1.0, 0.5, 0.3, 0.2, 0.1):
        ypw = apply_rejection(P, 0.0, rest, classes, rest_weight=w)
        recw = per_class_recall(yt, ypw)
        print(f"  rest_weight={w:.1f} window recall: " + "  ".join(f"{names[int(k)]} {v:.2f}" for k, v in recw.items()))
        ev = event_report(yt, ypw, gt, rt, cfg["hop_ms"], rest_label=rest,
                          brief_windows=brief_windows_for(cfg["window_ms"], cfg["hop_ms"]),
                          extra_rep_from=10 if cfg.get("extra_rest") else 10 ** 9)
        for n, r in ev.items():
            brief = {names[g]: round(v, 2) for g, v in r["brief_hit_rate"].items()}
            hit = {names[g]: round(v, 2) for g, v in r["hit_rate"].items()}
            wrong = {names[g]: round(v, 2) for g, v in r["wrong_events"].items()}
            print(f"      n={n}: false events/min at rest {f(r['false_per_min'])} (normal rest {f(r['false_per_min_calm'])}"
                  f" | long rest {f(r['false_per_min_long'])}) | quick ~0.5 s squeeze caught {brief} | "
                  f"whole hold fired at least once {hit} | other-gesture events per hold {wrong}")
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
