"""Mendeley sEMG hand-gesture dataset (ckwc76xr2z): 40 people, 4 channels, 2000 Hz.

Layout (verified from the dataset's own files and its segmentation script):
  <root>/sEMG-dataset/{filtered,raw}/{csv,mat}/<id>_{filtered,raw}.{csv,mat}
Each file is ONE continuous 640 s session (1,280,000 samples x 4 channels, fs = 2000 Hz).
A session has 5 cycles; each cycle starts at 4, 138, 272, 406, 540 s (seconds) and contains
10 slots of 10 s, one per gesture. In each slot the gesture is held for the first 6 s,
then the person rests (abduction and supination are held a further 4 s, see procedure.pptx).
Gesture order: rest, extension, flexion, ulnar deviation, radial deviation, grip,
abduction (all fingers), adduction (all fingers), supination, pronation.

This loader cuts the session into one Recording per (person, repetition, gesture):
the window [segment_start_s, segment_end_s) inside the 6 s slot. The default 1-5 s skips the
onset (reaction time) and the release, so segments hold the steady contraction.
.mat files are much faster to read than .csv (the .mat also stores fs).

Option `extra_rest: true` adds many more relaxed-arm segments, labelled rest, with repetition
number rep + 10 (so the calibration rest of repetition 0 stays the only calibration data):
  - seconds 7-10 of every slot except abduction and supination (those are held 10 s), and
  - 26 s from each 30 s break between cycles.
It gives the rest class far more data (use `class_weight: balanced_subsample` with it) and a more
realistic measure of false events per minute.
"""
import glob
import os
import re

import numpy as np

from src.preprocessing.filters import bandpass
from .base import EMGDataset, Recording

GESTURES = ["rest", "extension", "flexion", "ulnar_deviation", "radial_deviation",
            "grip", "abduction", "adduction", "supination", "pronation"]
REP_START_S = [4, 138, 272, 406, 540]
SLOT_S = 10


def _read_session(path, fmt, cfg):
    """Returns (data [samples x channels], fs)."""
    if fmt == "mat":
        from scipy.io import loadmat
        m = loadmat(path)
        fs = int(np.asarray(m["fs"]).ravel()[0]) if "fs" in m else int(cfg.get("fs", 2000))
        return np.asarray(m["data"], dtype=np.float64), fs
    if fmt == "csv":
        import pandas as pd
        return pd.read_csv(path, header=None).to_numpy(dtype=np.float64), int(cfg.get("fs", 2000))
    raise ValueError(f"format must be 'mat' or 'csv', got {fmt!r}")


class MendeleyDataset(EMGDataset):
    def load(self):
        c = self.cfg
        variant, fmt = c.get("variant", "filtered"), c.get("format", "mat")
        folder = os.path.join(c["root"], "sEMG-dataset", variant, fmt)
        files = glob.glob(os.path.join(folder, f"*_{variant}.{fmt}"))
        if not files:
            raise RuntimeError(f"No '*_{variant}.{fmt}' files in {folder}. Check `root`, `variant`, `format`.")
        files.sort(key=lambda p: int(re.match(r"(\d+)_", os.path.basename(p)).group(1)))
        if c.get("max_subjects"):
            files = files[: int(c["max_subjects"])]
        gmap = {k.lower(): int(v) for k, v in c.get("gesture_map", {g: i for i, g in enumerate(GESTURES)}).items()}
        unknown = set(gmap) - set(GESTURES)
        if unknown:
            raise ValueError(f"Unknown gesture keys {sorted(unknown)}; valid: {GESTURES}")
        seg0, seg1 = float(c.get("segment_start_s", 1.0)), float(c.get("segment_end_s", 5.0))
        if not 0 <= seg0 < seg1 <= 6:
            raise ValueError("Need 0 <= segment_start_s < segment_end_s <= 6 (the gesture is held 6 s).")
        recs = []
        for path in files:
            sid = re.match(r"(\d+)_", os.path.basename(path)).group(1)
            data, fs = _read_session(path, fmt, c)
            if c.get("session_bandpass"):          # filter the whole session once: no edge effects per segment
                data = bandpass(data, fs, **c["session_bandpass"])
            for rep, rep0 in enumerate(REP_START_S):
                for g, name in enumerate(GESTURES):
                    if name not in gmap:
                        continue
                    a = int(round((rep0 + g * SLOT_S + seg0) * fs))
                    b = int(round((rep0 + g * SLOT_S + seg1) * fs))
                    if b > len(data):
                        continue
                    recs.append(Recording(data[a:b].astype(np.float32), gmap[name], sid, fs,
                                          {"rep": rep, "gesture": name, "file": path}))
            if c.get("extra_rest") and "rest" in gmap:
                for rep, rep0 in enumerate(REP_START_S):
                    spans = [(rep0 + g * SLOT_S + 7, rep0 + g * SLOT_S + 10)
                             for g in range(10) if GESTURES[g] not in ("abduction", "supination")]
                    if rep < len(REP_START_S) - 1:
                        spans.append((rep0 + 100 + 2, rep0 + 100 + 28))
                    for t0, t1 in spans:
                        a, b = int(round(t0 * fs)), int(round(t1 * fs))
                        if b <= len(data):
                            recs.append(Recording(data[a:b].astype(np.float32), gmap["rest"], sid, fs,
                                                  {"rep": rep + 10, "gesture": "rest", "extra": True, "file": path}))
            if c.get("release_rest") and "rest" in gmap:
                # the hand OPENING after a 6 s hold, labelled rest: teaches the model that letting go of a
                # gesture is not another gesture (e.g. an opening fist is not 'spread fingers')
                r0s, r1s = (float(v) for v in c["release_rest"])
                for rep, rep0 in enumerate(REP_START_S):
                    for g, name in enumerate(GESTURES):
                        if name == "rest" or name not in gmap or name in ("abduction", "supination"):
                            continue                         # abduction and supination are held 10 s
                        a = int(round((rep0 + g * SLOT_S + r0s) * fs))
                        b = int(round((rep0 + g * SLOT_S + r1s) * fs))
                        if b <= len(data):
                            recs.append(Recording(data[a:b].astype(np.float32), gmap["rest"], sid, fs,
                                                  {"rep": rep + 10, "gesture": "rest", "extra": True,
                                                   "release_of": name, "file": path}))
        if not recs:
            raise RuntimeError("No segments produced; check gesture_map and the session length.")
        return recs
