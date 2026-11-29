import numpy as np
from src.training.splits import leave_subjects_out_splits


def test_no_subject_overlap():
    groups = np.array([f"S{i // 10}" for i in range(100)], dtype=object)
    for tr, te in leave_subjects_out_splits(groups, 5):
        assert not (set(groups[tr]) & set(groups[te]))
