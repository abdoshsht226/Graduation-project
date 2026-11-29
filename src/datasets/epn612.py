from .base import EMGDataset


class EPN612Dataset(EMGDataset):
    """EMG-EPN-612 (Zenodo 4023305): Myo armband, 612 users, JSON files.

    TODO:
      1. Download into data/raw/emg_epn_612; inspect one JSON file.
      2. Confirm channel count and sampling rate; put them in the config.
      3. The dataset has fixed train/test user groups: keep that split information in Recording.meta.
      4. 'relax' is the rest class (id 0); 'fist' is the closest thing to a squeeze.
    """

    def load(self):
        raise NotImplementedError("Wire this up after inspecting the downloaded files.")
