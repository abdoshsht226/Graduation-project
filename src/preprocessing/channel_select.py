import numpy as np


def evenly_spaced_channels(n_total, n_pick):
    """Pick channels evenly spread around a ring (assumes channels form a ring: verify per dataset)."""
    return np.round(np.linspace(0, n_total, n_pick, endpoint=False)).astype(int)


def select_channels(X, idx):
    """X: (..., channels)."""
    return X[..., list(idx)]
