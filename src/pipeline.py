"""config -> (X windows, y, groups). Channel count / sampling rate come from the config."""
from dataclasses import replace
import numpy as np
from src.datasets import get_dataset
from src.preprocessing.channel_select import evenly_spaced_channels
from src.preprocessing.filters import bandpass, notch, resample
from src.preprocessing.windowing import build_windowed_dataset


def model_fs(cfg):
    """Sampling rate the model works at: `resample_to` if set (e.g. the band's rate), else `fs`."""
    return int(cfg.get("resample_to") or cfg["fs"])


def prepare_recording(rec, cfg):
    sig, fs = rec.signal, rec.fs
    if cfg.get("channels"):
        sig = sig[:, cfg["channels"]]
    elif cfg.get("select"):
        sig = sig[:, evenly_spaced_channels(sig.shape[1], cfg["select"]["n_pick"])]
    if cfg.get("resample_to") and cfg["resample_to"] != fs:
        sig, fs = resample(sig, int(fs), int(cfg["resample_to"])), cfg["resample_to"]
    if cfg.get("bandpass"):
        sig = bandpass(sig, fs, **cfg["bandpass"])
    if cfg.get("notch_hz"):                     # mains hum (50 Hz in most countries); dry sensors pick up more
        sig = notch(sig, fs, cfg["notch_hz"])
    return replace(rec, signal=sig, fs=fs)


def build_xy(cfg):
    recs = [prepare_recording(r, cfg) for r in get_dataset(cfg).load()]
    return build_windowed_dataset(recs, cfg["window_ms"], cfg["hop_ms"])


def build_xy_meta(cfg):
    """Like build_xy but also returns the repetition number of every window (needed to keep the
    calibration repetition apart from the evaluation repetitions)."""
    from src.preprocessing.windowing import window_recording
    Xs, ys, gs, rs = [], [], [], []
    for rec in get_dataset(cfg).load():
        rec = prepare_recording(rec, cfg)
        X, y, g = window_recording(rec, cfg["window_ms"], cfg["hop_ms"])
        if len(y):
            Xs.append(X), ys.append(y), gs.append(g), rs.append(np.full(len(y), rec.meta.get("rep", -1)))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(rs)
