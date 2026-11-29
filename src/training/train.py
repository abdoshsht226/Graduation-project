import argparse
import numpy as np
import yaml

from src.evaluation.metrics import per_class_recall
from src.features.emg_features import extract_features
from src.models.classical import make_random_forest
from src.pipeline import build_xy
from src.training.splits import leave_subjects_out_splits


def cross_subject_eval(F, y, groups, model_factory=make_random_forest, n_splits=5):
    """Leave-subjects-out evaluation. Returns (accuracy per fold, all y_true, all y_pred)."""
    accs, yt, yp = [], [], []
    for tr, te in leave_subjects_out_splits(groups, n_splits):
        model = model_factory().fit(F[tr], y[tr])
        pred = model.predict(F[te])
        accs.append(float(np.mean(pred == y[te])))
        yt.append(y[te]), yp.append(pred)
    return accs, np.concatenate(yt), np.concatenate(yp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    X, y, groups = build_xy(cfg)
    F = extract_features(X)
    accs, yt, yp = cross_subject_eval(F, y, groups)
    print(f"windows: {len(y)}  subjects: {len(set(groups))}  features: {F.shape[1]}")
    print("fold accuracy:", [round(a, 3) for a in accs], " mean:", round(float(np.mean(accs)), 3))
    print("per-class recall:", {int(k): round(float(v), 3) for k, v in per_class_recall(yt, yp).items()})


if __name__ == "__main__":
    main()
