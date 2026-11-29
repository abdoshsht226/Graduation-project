from .base import EMGDataset


class MetaGNIDataset(EMGDataset):
    """Meta generic-neuromotor-interface (16-channel wristband, 2 kHz).  [LATER]

    TODO: read the repo README for the download and file format, then convert the discrete
    gesture data to Recording objects. Selecting 6 channels and resampling happens in
    src/pipeline.py via the config, not here.
    """

    def load(self):
        raise NotImplementedError("Do this last.")
