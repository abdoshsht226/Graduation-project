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
