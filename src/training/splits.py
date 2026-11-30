import numpy as np
from sklearn.model_selection import GroupKFold


def leave_subjects_out_splits(groups, n_splits=5):
    """Yield (train_idx, test_idx) where no subject appears in both."""
    n_splits = min(n_splits, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups):
        assert_no_subject_leak(groups, tr, te)
        yield tr, te


def assert_no_subject_leak(groups, train_idx, test_idx):
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise AssertionError(f"Subjects in both train and test: {sorted(overlap)}")


def leave_reps_out_splits(groups, reps, n_splits=5, min_rep=1):
    """For one person (or a few): train and test on DIFFERENT repetitions of the gestures, so windows
    of one hold are never in both. Repetitions below `min_rep` are never tested (rest repetition 0
    is the calibration step). Yields (train_idx, test_idx)."""
    reps = np.asarray(reps)
    key = np.array([f"{g}|{r}" for g, r in zip(groups, reps)])
    n_splits = min(n_splits, len(np.unique(key[reps >= min_rep])))
    if n_splits < 2:
        raise ValueError("Need at least 2 repetitions of the gestures to evaluate.")
    for tr, te in GroupKFold(n_splits=n_splits).split(np.zeros(len(reps)), groups=key):
        yield tr, te[reps[te] >= min_rep]
