"""Does a short gesture calibration help a NEW user? Measured on the Mendeley data.

    python -m scripts.gesture_calibration_eval --config configs/actions_mendeley.yaml

For every held-out person (never seen by the main model), repetition 0 plays the role of the app's
calibration: relaxed hand plus one hold of each gesture (seconds 1-5, about 2 holds of 2 s). A small
personal model is trained on it and mixed with the main model (same rule as
GesturePredictor.calibrate_gestures). Testing is on repetitions 1-4 of the same person only.
weight 0 = main model alone, 1 = personal model alone.
"""
import argparse

import numpy as np
import yaml

from src.evaluation.events import brief_windows_for, event_report
from src.evaluation.metrics import per_class_recall
from src.models.classical import make_random_forest
from src.training.experiment import load_features, model_factory
from src.training.splits import leave_subjects_out_splits

WEIGHTS = (0.0, 0.3, 0.5, 0.7, 1.0)


def run(cfg, n_splits=5, weights=WEIGHTS, debounce=3):
    names = {v: k for k, v in cfg["classes"].items()}
    F, y, groups, reps = load_features(cfg)
    factory = model_factory(cfg)
    out = {w: ([], []) for w in weights}
    gt, rt = [], []
    for tr, te in leave_subjects_out_splits(groups, n_splits):
        base = factory().fit(F[tr], y[tr])
        cols = {int(c): i for i, c in enumerate(base.classes_)}
        for s in np.unique(groups[te]):
            cal = te[(groups[te] == s) & (reps[te] == 0)]
            test = te[(groups[te] == s) & (reps[te] >= 1)]
            P = base.predict_proba(F[test])
            personal = make_random_forest(class_weight="balanced").fit(F[cal], y[cal])
            Q = np.zeros_like(P)
            Q[:, [cols[int(c)] for c in personal.classes_]] = personal.predict_proba(F[test])
            for w in weights:
                out[w][0].append(y[test])
                out[w][1].append(base.classes_[((1 - w) * P + w * Q).argmax(axis=1)])
            gt.append(groups[test]), rt.append(reps[test])
    gt, rt = np.concatenate(gt), np.concatenate(rt)
    results = {}
    for w in weights:
        yt, yp = np.concatenate(out[w][0]), np.concatenate(out[w][1])
        rec = per_class_recall(yt, yp)
        ev = event_report(yt, yp, gt, rt, cfg["hop_ms"], debounce_list=(debounce,),
                          brief_windows=brief_windows_for(cfg["window_ms"], cfg["hop_ms"]),
                          rest_label=cfg.get("rest_label", 0), extra_rep_from=10 ** 9)[debounce]
        results[w] = (float(np.mean(yt == yp)), rec, ev)
        print(f"weight {w:.1f}: accuracy {np.mean(yt == yp):.3f} | recall "
              + " ".join(f"{names[int(k)]} {v:.2f}" for k, v in rec.items())
              + f" | n={debounce}: false events/min at rest {ev['false_per_min']:.1f}"
              + " | quick ~0.5 s gesture caught " + str({names[g]: round(v, 2) for g, v in ev["brief_hit_rate"].items()})
              + " | other-gesture events per hold " + str({names[g]: round(v, 2) for g, v in ev["wrong_events"].items()}))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--debounce", type=int, default=3, help="windows in a row before a gesture fires")
    a = ap.parse_args()
    run(yaml.safe_load(open(a.config)), debounce=a.debounce)
