"""4-channel sEMG, 40 subjects, 10 gestures (Mendeley Data ckwc76xr2z).

The file layout was NOT verified (no access to the files when this was written), so the loader
is driven by the config. Run `python scripts/inspect_mendeley.py <folder>` first, then set in
configs/datasets/mendeley_4ch.yaml:
  reader          csv | txt | npy | mat | xlsx
  file_glob       which files to read, e.g. "**/*.csv"
  subject_regex   regex with ONE group matching the subject id in the file path
  gesture_regex   regex with ONE group matching the gesture key in the file path
  gesture_map     {gesture key (lowercase) -> gesture id}; keys not listed are skipped
  fs, n_channels, plus (if needed) skiprows / usecols / delimiter / mat_key
Works when subject and gesture are encoded in folder or file names, one file per repetition
(or per gesture). If they are stored INSIDE the files instead, extend `load()` for that layout.
"""
import glob
import os
import re

import numpy as np

from .base import EMGDataset, Recording


def _read(path, cfg):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt"):
        return np.loadtxt(path, delimiter=cfg.get("delimiter", ","),
                          skiprows=cfg.get("skiprows", 0), usecols=cfg.get("usecols"))
    if ext == ".npy":
        return np.load(path)
    if ext == ".mat":
        from scipy.io import loadmat
        return np.asarray(loadmat(path)[cfg["mat_key"]])
    if ext in (".xlsx", ".xls"):
        import pandas as pd
        return pd.read_excel(path, header=cfg.get("header", 0)).to_numpy(dtype=float)
    raise ValueError(f"Unsupported file type: {path}")


def _orient(sig, n_ch, path):
    sig = np.atleast_2d(sig)
    if sig.shape[1] != n_ch and sig.shape[0] == n_ch:
        sig = sig.T
    if sig.shape[1] != n_ch:
        raise ValueError(f"{path}: shape {sig.shape} does not match n_channels={n_ch}. "
                         "Set `usecols` (e.g. to drop a time column) or fix n_channels.")
    return sig


class MendeleyDataset(EMGDataset):
    def load(self):
        c = self.cfg
        if not c.get("fs"):
            raise ValueError("Set `fs` (sampling rate in Hz) in the config first.")
        subj_re, ges_re = re.compile(c["subject_regex"]), re.compile(c["gesture_regex"])
        gmap = {str(k).lower(): int(v) for k, v in c["gesture_map"].items()}
        files = sorted(glob.glob(os.path.join(c["root"], c.get("file_glob", "**/*.*")), recursive=True))
        recs = []
        for path in files:
            if not os.path.isfile(path):
                continue
            p = path.replace(os.sep, "/")
            ms, mg = subj_re.search(p), ges_re.search(p)
            if not (ms and mg) or mg.group(1).lower() not in gmap:
                continue
            sig = _orient(_read(path, c), c["n_channels"], path)
            recs.append(Recording(sig.astype(np.float32), gmap[mg.group(1).lower()],
                                  ms.group(1), c["fs"], {"file": path}))
        if not recs:
            raise RuntimeError(f"No recordings matched under {c['root']}. Check file_glob, "
                               "subject_regex, gesture_regex and gesture_map against the real file names.")
        return recs
