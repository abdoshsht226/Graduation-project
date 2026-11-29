from .base import Recording, EMGDataset
from .synthetic import SyntheticDataset
from .mendeley import MendeleyDataset
from .epn612 import EPN612Dataset
from .meta_gni import MetaGNIDataset
from .own_data import OwnDataset

REGISTRY = {
    "synthetic": SyntheticDataset,
    "mendeley": MendeleyDataset,
    "epn612": EPN612Dataset,
    "meta_gni": MetaGNIDataset,
    "own": OwnDataset,
}


def get_dataset(cfg):
    return REGISTRY[cfg["name"]](cfg)
