"""Standard format every dataset is converted to."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Recording:
    signal: np.ndarray              # (n_samples, n_channels)
    labels: object                  # int (whole recording = one gesture) or (n_samples,) array
    subject_id: str
    fs: float                       # sampling rate in Hz
    meta: dict = field(default_factory=dict)


class EMGDataset:
    """Subclasses implement load() -> list[Recording]. Nothing else may depend on dataset details."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def load(self):
        raise NotImplementedError
