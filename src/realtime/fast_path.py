"""Streaming classifier. Fast path = short window for click-like gestures; slow_path.py reuses it."""
import numpy as np
from src.preprocessing.windowing import ms_to_samples
from src.realtime.debounce import Debouncer
from src.serving.schemas import Prediction


class StreamingClassifier:
    def __init__(self, predict_proba, feature_fn, fs, n_channels, window_ms, hop_ms,
                 confidence_threshold=0.8, debounce_windows=2, classes=None, rest_label=0):
        self.predict_proba, self.feature_fn = predict_proba, feature_fn
        self.win, self.hop = ms_to_samples(window_ms, fs), ms_to_samples(hop_ms, fs)
        self.fs, self.thr, self.rest = fs, confidence_threshold, rest_label
        self.classes = classes
        self.buf = np.zeros((0, n_channels), dtype=np.float32)
        self.deb = Debouncer(debounce_windows, rest_label)
        self.n_seen = 0                                  # samples consumed so far

    def push_labels(self, chunk):
        """Feed new samples; returns [(t_ms, label, confidence)], one per window processed.
        Windows below the confidence threshold are reported as rest."""
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
        out = []
        while len(self.buf) >= self.win:
            proba = self.predict_proba(self.feature_fn(self.buf[None, :self.win]))[0]
            k = int(proba.argmax())
            label = int(self.classes[k]) if self.classes is not None else k
            conf = float(proba[k])
            if conf < self.thr:
                label = self.rest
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
