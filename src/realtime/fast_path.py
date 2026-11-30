"""Streaming classifier. Fast path = short window for click-like gestures; slow_path.py reuses it."""
import numpy as np
from src.preprocessing.windowing import ms_to_samples
from src.models.rest_rejection import apply_rejection
from src.realtime.debounce import Debouncer
from src.serving.schemas import Prediction


class StreamingClassifier:
    def __init__(self, predict_proba, feature_fn, fs, n_channels, window_ms, hop_ms,
                 confidence_threshold=0.8, debounce_windows=2, classes=None, rest_label=0,
                 rest_weight=1.0):
        self.predict_proba, self.feature_fn = predict_proba, feature_fn
        self.win, self.hop = ms_to_samples(window_ms, fs), ms_to_samples(hop_ms, fs)
        self.fs, self.thr, self.rest = fs, confidence_threshold, rest_label
        self.classes, self.rest_weight = classes, rest_weight
        self.buf = np.zeros((0, n_channels), dtype=np.float32)
        self.deb = Debouncer(debounce_windows, rest_label)
        self.n_seen = 0                                  # samples consumed so far

    def push_labels(self, chunk):
        """Feed new samples; returns [(t_ms, label, confidence)], one per window processed.
        Same decision rule as the offline evaluation (src.models.rest_rejection.apply_rejection):
        the rest probability is scaled by `rest_weight`, and windows below the confidence threshold
        are reported as rest."""
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
        out = []
        while len(self.buf) >= self.win:
            proba = np.asarray(self.predict_proba(self.feature_fn(self.buf[None, :self.win])))
            classes = np.arange(proba.shape[1]) if self.classes is None else np.asarray(self.classes)
            label = int(apply_rejection(proba, self.thr, self.rest, classes, self.rest_weight)[0])
            weighted = proba[0].copy()
            if self.rest in classes:
                weighted[int(np.where(classes == self.rest)[0][0])] *= self.rest_weight
            conf = float(proba[0, int(weighted.argmax())])
            t_ms = int((self.n_seen + self.win) * 1000 / self.fs)
            out.append((t_ms, label, conf))
            self.buf, self.n_seen = self.buf[self.hop:], self.n_seen + self.hop
        return out

    def push(self, chunk):
        """Like push_labels but returns Prediction events only when a gesture starts (debounced)."""
        events = []
        for t_ms, label, conf in self.push_labels(chunk):
            fired = self.deb.update(label)
            if fired is not None:
                events.append(Prediction(fired, conf, t_ms))
        return events
