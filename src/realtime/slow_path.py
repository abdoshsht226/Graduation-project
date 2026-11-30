"""Slow path: longer window, more accurate, for gestures that can wait (see configs/realtime.yaml)."""
from src.realtime.fast_path import StreamingClassifier


def make_slow_path(predict_proba, feature_fn, fs, n_channels, cfg, classes=None):
    c = cfg["slow_path"]
    return StreamingClassifier(predict_proba, feature_fn, fs, n_channels, c["window_ms"], c["hop_ms"],
                               c["confidence_threshold"], c["debounce_windows"], classes,
                               rest_weight=c.get("rest_weight", 1.0))
