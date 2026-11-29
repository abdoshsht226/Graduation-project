import numpy as np
from src.datasets.base import Recording
from src.preprocessing.windowing import sliding_windows, window_recording


def test_sliding_windows_shape():
    x = np.zeros((1000, 4))
    assert sliding_windows(x, 200, 100).shape == (9, 200, 4)


def test_scalar_label_and_groups():
    rec = Recording(np.random.randn(400, 3), 2, "S01", 200)
    X, y, g = window_recording(rec, 200, 100)
    assert len(y) == len(g) == X.shape[0] and set(y) == {2} and set(g) == {"S01"}


def test_mixed_windows_dropped():
    labels = np.concatenate([np.zeros(200, int), np.ones(200, int)])
    rec = Recording(np.random.randn(400, 3), labels, "S01", 200)
    # fs=200 Hz -> 1000 ms = 200 samples, 500 ms hop = 100 samples
    X, y, _ = window_recording(rec, 1000, 500, purity=0.9)
    assert len(y) == 2          # the window straddling the change is dropped
