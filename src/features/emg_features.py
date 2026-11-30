import numpy as np


def _features(X):
    mav = np.mean(np.abs(X), axis=1)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    d = np.diff(X, axis=1)
    wl = np.sum(np.abs(d), axis=1)
    zc = np.sum(X[:, :-1] * X[:, 1:] < 0, axis=1)       # no amplitude threshold (add one for noisy data)
    ssc = np.sum(d[:, :-1] * d[:, 1:] < 0, axis=1)
    return np.concatenate([mav, rms, wl, zc, ssc], axis=1).astype(np.float32)


def extract_features(X, chunk=4096):
    """X: (n_windows, win, ch) -> (n_windows, ch*5): MAV, RMS, WL, ZC, SSC per channel.
    Processed in chunks so that large datasets do not need several GB of temporary memory."""
    if len(X) <= chunk:
        return _features(X)
    return np.concatenate([_features(X[i:i + chunk]) for i in range(0, len(X), chunk)])
