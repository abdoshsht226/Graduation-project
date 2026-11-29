import numpy as np


def ms_to_samples(ms, fs):
    return max(1, int(round(ms * fs / 1000.0)))


def sliding_windows(signal, win, hop):
    """(n, ch) -> (n_windows, win, ch)."""
    n = signal.shape[0]
    if n < win:
        return np.empty((0, win, signal.shape[1]), dtype=signal.dtype)
    starts = np.arange(0, n - win + 1, hop)
    return signal[starts[:, None] + np.arange(win)[None, :]]


def window_recording(rec, win_ms, hop_ms, purity=0.8):
    """Window one Recording. Windows whose label is mixed (below `purity`) are dropped,
    so transitions between gestures do not create noisy labels."""
    win, hop = ms_to_samples(win_ms, rec.fs), ms_to_samples(hop_ms, rec.fs)
    X = sliding_windows(rec.signal, win, hop)
    n = X.shape[0]
    if np.ndim(rec.labels) == 0:
        y = np.full(n, int(rec.labels))
        keep = np.ones(n, dtype=bool)
    else:
        y = np.zeros(n, dtype=int)
        keep = np.zeros(n, dtype=bool)
        for i in range(n):
            seg = rec.labels[i * hop: i * hop + win]
            vals, counts = np.unique(seg, return_counts=True)
            if counts.max() / win >= purity:
                y[i], keep[i] = vals[counts.argmax()], True
    groups = np.array([rec.subject_id] * n, dtype=object)
    return X[keep], y[keep], groups[keep]


def build_windowed_dataset(recordings, win_ms, hop_ms, purity=0.8):
    Xs, ys, gs = [], [], []
    for rec in recordings:
        X, y, g = window_recording(rec, win_ms, hop_ms, purity)
        if len(y):
            Xs.append(X), ys.append(y), gs.append(g)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
