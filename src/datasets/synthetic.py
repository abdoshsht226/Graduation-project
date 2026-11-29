"""Fake EMG, only to test that the pipeline runs end to end. NOT a result."""
import numpy as np
from .base import EMGDataset, Recording


class SyntheticDataset(EMGDataset):
    def load(self):
        c = self.cfg
        rng = np.random.default_rng(c.get("seed", 0))
        fs = c.get("fs", 200)
        n_ch = c.get("n_channels", 8)
        n_sub, n_g, reps = c.get("n_subjects", 12), c.get("n_gestures", 4), c.get("reps", 5)
        dur_s = c.get("duration_s", 2)
        patterns = rng.uniform(0.5, 3.0, size=(n_g, n_ch))
        patterns[0] = 0.3                                   # rest = low activity
        recs = []
        for s in range(n_sub):
            subj_gain = rng.uniform(0.7, 1.3, size=n_ch)    # person-to-person variation
            for g in range(n_g):
                for r in range(reps):
                    n = int(fs * dur_s)
                    sig = rng.normal(0, 1, (n, n_ch)) * patterns[g] * subj_gain
                    recs.append(Recording(sig.astype(np.float32), g, f"S{s:02d}", fs, {"rep": r}))
        return recs
