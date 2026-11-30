"""Shared steps for train_actions.py and window_sweep.py: config -> features, and honest evaluation."""
import numpy as np

from src.features.emg_features import extract_features
from src.features.emg_features_v2 import extract_features_v2, normalize_by_rest
from src.models.classical import make_hgb, make_lda, make_random_forest
from src.pipeline import build_xy_meta, model_fs
from src.training.splits import leave_reps_out_splits, leave_subjects_out_splits

MODELS = {"rf": make_random_forest, "lda": make_lda, "hgb": make_hgb}


def feature_function(cfg):
    """Window array (n, win, ch) -> features, as chosen in the config (`features`: v1 or v2)."""
    if cfg.get("features", "v1") == "v2":
        return lambda X: extract_features_v2(X, model_fs(cfg))
    return extract_features


def load_features(cfg):
    """Returns F, y, groups, reps. With `normalize: rest` every person is normalized with their own
    rest signal from repetition 0 (the calibration step)."""
    X, y, g, reps = build_xy_meta(cfg)
    F = feature_function(cfg)(X)
    if cfg.get("normalize") == "rest":
        F = normalize_by_rest(F, y, g, reps, cfg.get("rest_label", 0))
    return F, y, g, reps


def evaluate_holdout_full(F, y, groups, reps, factory, n_splits=5):
    """Leave-subjects-out. Tests only on repetitions 1-4 (repetition 0's rest is the calibration).
    Returns y_true, y_pred, groups, reps of all held-out windows, still in time order per segment."""
    yt, yp, gt, rt = [], [], [], []
    for tr, te in leave_subjects_out_splits(groups, n_splits):
        te = te[reps[te] >= 1]
        yt.append(y[te]), yp.append(factory().fit(F[tr], y[tr]).predict(F[te]))
        gt.append(groups[te]), rt.append(reps[te])
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(gt), np.concatenate(rt)


def evaluate_holdout(F, y, groups, reps, factory, n_splits=5):
    """Same, returning only (y_true, y_pred)."""
    yt, yp, _, _ = evaluate_holdout_full(F, y, groups, reps, factory, n_splits)
    return yt, yp


def model_factory(cfg):
    """Model chosen in the config (`model`: rf|lda|hgb; `class_weight` applies to rf)."""
    name = cfg.get("model", "rf")
    if name == "rf":
        cw = cfg.get("class_weight")
        return lambda: make_random_forest(class_weight=cw)
    return MODELS[name]


def evaluation_mode(cfg, groups):
    """'people' = test on people not seen in training (needs 2+ people); 'repetitions' = same person(s),
    test on repetitions not seen in training (for a personal model). Config key `evaluation`, else
    automatic: 'repetitions' when there is only one person."""
    return cfg.get("evaluation") or ("people" if len(np.unique(groups)) > 1 else "repetitions")


def evaluate_holdout_proba(F, y, groups, reps, factory, n_splits=5, mode="people"):
    """Like evaluate_holdout_full but returns class probabilities, so a confidence threshold can be tested.
    Returns y_true, probabilities (n, classes), classes, groups, reps."""
    yt, P, gt, rt, classes = [], [], [], [], None
    splits = (leave_subjects_out_splits(groups, n_splits) if mode == "people"
              else leave_reps_out_splits(groups, reps, n_splits))
    for tr, te in splits:
        te = te[reps[te] >= 1]
        if not len(te):
            continue
        model = factory().fit(F[tr], y[tr])
        if classes is None:
            classes = model.classes_
        elif not np.array_equal(classes, model.classes_):
            raise ValueError("A class is missing from the training part of a fold.")
        yt.append(y[te]), P.append(model.predict_proba(F[te])), gt.append(groups[te]), rt.append(reps[te])
    return np.concatenate(yt), np.concatenate(P), classes, np.concatenate(gt), np.concatenate(rt)
