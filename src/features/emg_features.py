import numpy as np


def extract_features(X):
    """X: (n_windows, win, ch) -> (n_windows, ch*5): MAV, RMS, WL, ZC, SSC per channel."""
    mav = np.mean(np.abs(X), axis=1)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    d = np.diff(X, axis=1)
    wl = np.sum(np.abs(d), axis=1)
    zc = np.sum(X[:, :-1] * X[:, 1:] < 0, axis=1)       # no amplitude threshold (add one for noisy data)
    ssc = np.sum(d[:, :-1] * d[:, 1:] < 0, axis=1)
    return np.concatenate([mav, rms, wl, zc, ssc], axis=1).astype(np.float32)
