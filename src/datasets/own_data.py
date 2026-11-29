"""Loader for sessions recorded with our band + app. Format: docs/recording_protocol.md"""
import glob
import os
import re
import numpy as np
from .base import EMGDataset, Recording


class OwnDataset(EMGDataset):
    def load(self):
        root = self.cfg.get("root", "data/own_recordings")
        fs = self.cfg["fs"]
        recs = []
        for path in sorted(glob.glob(os.path.join(root, "*.csv"))):
            m = re.search(r"subject-([^_]+)_session-(\d+)", os.path.basename(path))
            subject = m.group(1) if m else os.path.basename(path)
            with open(path) as f:
                header = f.readline().strip().split(",")
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            ch_idx = [i for i, h in enumerate(header) if re.fullmatch(r"ch\d+", h)]
            label_idx = header.index("gesture_id")
            recs.append(Recording(
                signal=data[:, ch_idx].astype(np.float32),
                labels=data[:, label_idx].astype(int),      # per-sample labels
                subject_id=subject, fs=fs,
                meta={"file": path, "session": m.group(2) if m else None},
            ))
        return recs
