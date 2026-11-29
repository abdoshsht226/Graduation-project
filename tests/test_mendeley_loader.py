import os
import tempfile
import numpy as np
from src.datasets.mendeley import MendeleyDataset


def test_loader_reads_layout_from_config():
    with tempfile.TemporaryDirectory() as root:
        for s in ["S01", "S02"]:
            for g in ["rest", "grip", "other"]:
                os.makedirs(os.path.join(root, s, g))
                np.savetxt(os.path.join(root, s, g, "rep1.csv"), np.random.randn(100, 4), delimiter=",")
        cfg = {"root": root, "fs": 200, "n_channels": 4, "reader": "csv", "file_glob": "**/*.csv",
               "subject_regex": r"(S\d+)", "gesture_regex": r"/(rest|grip|other)/",
               "gesture_map": {"rest": 0, "grip": 1}}
        recs = MendeleyDataset(cfg).load()
        assert len(recs) == 4 and {r.labels for r in recs} == {0, 1}      # 'other' skipped
        assert {r.subject_id for r in recs} == {"S01", "S02"} and recs[0].signal.shape == (100, 4)
