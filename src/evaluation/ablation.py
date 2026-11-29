import numpy as np
from src.features.emg_features import extract_features
from src.preprocessing.channel_select import evenly_spaced_channels, select_channels
from src.training.train import cross_subject_eval


def channel_ablation(X, y, groups, channel_counts, n_splits=5):
    """Accuracy vs number of channels. X: (n_windows, win, ch) windowed signal.
    Returns {n_channels: (mean_acc, std_acc)}."""
    out = {}
    for k in channel_counts:
        idx = evenly_spaced_channels(X.shape[-1], k)
        accs, _, _ = cross_subject_eval(extract_features(select_channels(X, idx)), y, groups, n_splits=n_splits)
        out[int(k)] = (float(np.mean(accs)), float(np.std(accs)))
    return out
