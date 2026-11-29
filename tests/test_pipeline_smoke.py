import numpy as np
import yaml
from src.evaluation.ablation import channel_ablation
from src.features.emg_features import extract_features
from src.pipeline import build_xy
from src.realtime.debounce import Debouncer
from src.training.train import cross_subject_eval


def _cfg():
    return yaml.safe_load(open("configs/datasets/synthetic.yaml"))


def test_baseline_runs_and_beats_chance():
    X, y, g = build_xy(_cfg())
    accs, _, _ = cross_subject_eval(extract_features(X), y, g, n_splits=3)
    assert np.mean(accs) > 0.5          # 4 classes: chance is 0.25


def test_ablation_runs():
    X, y, g = build_xy(_cfg())
    res = channel_ablation(X, y, g, [4, 6, 8], n_splits=3)
    assert set(res) == {4, 6, 8}


def test_debouncer_fires_once():
    d = Debouncer(2)
    out = [d.update(l) for l in [0, 1, 1, 1, 1, 0, 2, 2]]
    assert out == [None, None, 1, None, None, None, None, 2]
