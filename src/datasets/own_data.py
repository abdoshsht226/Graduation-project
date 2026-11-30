"""Loader for sessions recorded with our band + app. Format: docs/recording_protocol.md

    <root>/subject-<ID>_session-<N>.csv     columns: t_ms, ch0, ch1, ..., chK, gesture_id [, IMU columns]

`gesture_id` is the label the app was SHOWING (the prompt), per sample; 0 = rest.
Each session is cut into segments where the label stays the same. Each segment becomes one Recording:
  - meta["rep"] = which occurrence of that gesture it is for this person (0 = first), counted over the
    person's sessions in session order. The first rest segment (the 5 s rest that starts the protocol)
    is rest repetition 0, which the training uses as the calibration step.
  - `trim_ms` (default 300) is cut from the start and the end of every segment: the person reacts to
    the prompt late and releases early, so those samples carry the wrong label.

Config keys: root, fs (required; checked against t_ms when the file has it),
n_channels, gesture_map (optional: {name: gesture_id} to keep only some gestures; others are dropped),
session_bandpass (optional, filters the whole session once before cutting), trim_ms, min_segment_ms.
"""
import glob
import os
import re

import numpy as np

from src.preprocessing.filters import bandpass
from .base import EMGDataset, Recording


def _session_number(path):
    m = re.search(r"session-(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def measured_fs(t_ms):
    """Sampling rate from the timestamps (median step, robust to a few dropped samples)."""
    steps = np.diff(np.asarray(t_ms, dtype=np.float64))
    steps = steps[steps > 0]
    return 1000.0 / float(np.median(steps)) if len(steps) else None


def label_runs(labels):
    """[(start, end, label)] of consecutive equal labels."""
    labels = np.asarray(labels)
    change = np.where(labels[1:] != labels[:-1])[0] + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    return [(int(a), int(b), int(labels[a])) for a, b in zip(starts, ends)]


class OwnDataset(EMGDataset):
    def load(self):
        import pandas as pd
        c = self.cfg
        root = c.get("root", "data/own_recordings")
        paths = glob.glob(os.path.join(root, "*.csv"))
        if not paths:
            raise RuntimeError(f"No .csv recordings in {root}. See docs/recording_protocol.md.")
        keep = set(int(v) for v in c["gesture_map"].values()) if c.get("gesture_map") else None
        trim_s = float(c.get("trim_ms", 300)) / 1000.0
        min_s = float(c.get("min_segment_ms", 500)) / 1000.0
        counts, recs = {}, []
        for path in sorted(paths, key=lambda p: (re.sub(r"_session-\d+.*", "", os.path.basename(p)),
                                                 _session_number(p))):
            m = re.search(r"subject-([^_]+)", os.path.basename(path))
            subject = m.group(1) if m else os.path.splitext(os.path.basename(path))[0]
            df = pd.read_csv(path)
            df.columns = [str(h).strip() for h in df.columns]
            ch_cols = sorted([h for h in df.columns if re.fullmatch(r"ch\d+", h)], key=lambda h: int(h[2:]))
            if not ch_cols or "gesture_id" not in df.columns:
                raise ValueError(f"{path}: needs columns ch0, ch1, ... and gesture_id.")
            fs_t = measured_fs(df["t_ms"].to_numpy()) if "t_ms" in df.columns else None
            fs = c.get("fs")
            if fs is None:
                hint = f" The timestamps say about {fs_t:.0f} Hz." if fs_t else ""
                raise ValueError(f"Set fs (samples per second) in the config.{hint}")
            if fs_t and abs(fs_t - fs) / fs > 0.05:
                raise ValueError(f"{path}: timestamps say about {fs_t:.0f} Hz but the config says fs: {fs}.")
            sig = df[ch_cols].to_numpy(dtype=np.float64)
            if c.get("n_channels") and sig.shape[1] != int(c["n_channels"]) and not c.get("channels"):
                raise ValueError(f"{path}: {sig.shape[1]} channels but the config says n_channels: {c['n_channels']}.")
            if c.get("session_bandpass"):
                sig = bandpass(sig, fs, **c["session_bandpass"])
            cut = int(round(trim_s * fs))
            for a, b, g in label_runs(df["gesture_id"].to_numpy().astype(int)):
                if keep is not None and g not in keep:
                    continue
                a2, b2 = a + cut, b - cut
                if (b2 - a2) < min_s * fs:
                    continue
                rep = counts.get((subject, g), 0)
                counts[(subject, g)] = rep + 1
                recs.append(Recording(sig[a2:b2].astype(np.float32), g, subject, fs,
                                      {"rep": rep, "file": path, "session": _session_number(path),
                                       "start_s": a2 / fs}))
        if not recs:
            raise RuntimeError("No usable segments: check gesture_id values, gesture_map and trim_ms.")
        return recs
