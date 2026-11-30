"""Richer EMG features than emg_features.py (which has MAV, RMS, WL, ZC, SSC).

Per channel it adds: log RMS, RMS share of the total over channels (the spatial pattern of the
muscle activity, independent of how strong the person is), mean and median frequency, and the
share of power in four bands. Designed for fs around 2000 Hz: with a much lower fs the upper
bands are empty (constant zeros), which is harmless but uninformative.
Output columns: [5 base features] + log_rms + rms_share + mean_freq + median_freq + 4 band shares,
each block with one column per channel.
"""
import numpy as np

from .emg_features import _features

BANDS = [(20, 60), (60, 120), (120, 250), (250, 450)]


def _spectral(X, fs):
    n = X.shape[1]
    P = np.abs(np.fft.rfft(X - X.mean(axis=1, keepdims=True), axis=1)) ** 2     # (n, freqs, ch)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    total = P.sum(axis=1) + 1e-12                                                # (n, ch)
    mean_f = (P * f[None, :, None]).sum(axis=1) / total
    median_f = f[(np.cumsum(P, axis=1) >= total[:, None, :] / 2).argmax(axis=1)]
    bands = [P[:, (f >= lo) & (f < hi), :].sum(axis=1) / total for lo, hi in BANDS]
    return mean_f, median_f, bands


def extract_features_v2(X, fs, chunk=2048):
    """X: (n_windows, win, ch) -> (n_windows, ch * 13) float32."""
    out = []
    for i in range(0, len(X), chunk):
        Xc = X[i:i + chunk].astype(np.float32)
        rms = np.sqrt(np.mean(Xc ** 2, axis=1))
        share = rms / (rms.sum(axis=1, keepdims=True) + 1e-8)
        mean_f, median_f, bands = _spectral(Xc, fs)
        out.append(np.concatenate([_features(Xc), np.log(rms + 1e-8), share, mean_f, median_f, *bands],
                                  axis=1).astype(np.float32))
    return np.concatenate(out)


def calibration_stats(F_rest):
    """Mean and spread of a person's REST features (what the app's 'relax' step records)."""
    mu = F_rest.mean(axis=0)
    sd = np.maximum(F_rest.std(axis=0), 1e-3 * np.maximum(np.abs(mu), 1.0))
    return mu, sd


def apply_calibration(F, mu, sd):
    return (F - mu) / sd


def normalize_by_rest(F, y, groups, reps, rest_label=0, calib_rep=0):
    """Per-person normalization with that person's own REST signal only (no gesture labels used).
    This imitates the deck's calibration step ('relax'): rest windows of repetition `calib_rep`
    give each person's mean and spread, and all of that person's features are z-scored with them.
    Evaluate on the other repetitions, never on the calibration windows."""
    F = F.copy()
    for s in np.unique(groups):
        m = groups == s
        mu, sd = calibration_stats(F[m & (y == rest_label) & (reps == calib_rep)])
        F[m] = apply_calibration(F[m], mu, sd)
    return F
