"""Live gesture prediction: raw EMG chunks in, gesture changes out. This is what the app calls.

The model only says WHICH gesture is active. The app decides what each gesture does (the user's
own gesture -> action mapping), so nothing here knows about clicks or scrolling.

    p = GesturePredictor.from_file("results/action_model.joblib", fs=1000)
    p.calibrate(rest_signal)          # a few seconds of the user's RELAXED hand, shape (n, channels)
    for chunk in stream:              # any chunk size, shape (n, channels)
        for event in p.push(chunk):
            app.handle(event)         # {"gesture_id": 1, "gesture": "grip", "confidence": 0.81, "timestamp_ms": 5300}

An event is sent each time the active gesture CHANGES, including back to rest (gesture_id 0).
So the app can do a click when grip starts, and keep scrolling while adduction is active until the
next event arrives. A change is accepted only after `debounce_windows` windows in a row agree
(with the model's 300 ms window and 150 ms hop, 3 windows = about 0.6 s after the gesture starts, so a
gesture must be held about 0.6 s; debounce_windows=2 reacts at about 0.45 s with more false events).
Two optional refinements (measured in docs/long_grip_scroll.md):
  release_windows   : windows in a row needed to report a RETURN to rest (default: debounce_windows).
                      2 reports the end of a grip sooner: short clicks are recognized as short more often.
  confirm_windows   : {gesture_id: windows} for gestures that must last longer before they are reported,
                      e.g. {2: 5} so a closing fist that briefly looks like spread fingers does not right-click.
  release_block     : {"gesture": 2, "after": 1, "start_s": 0.6, "end_s": 1.0} ignores `gesture` (spread
                      fingers) around `after` (grip): during the first start_s of a grip it counts as grip (the
                      closing fist), while the grip lasts and for end_s after it it counts as rest (the opening
                      hand). Done here, window by window, NOT on the events in the app: an ignored event would
                      leave the app unaware of a real right click that follows.

Optional gesture calibration (recommended for a new device or user, about 30 s): after calibrate(),
    p.calibrate_gestures({1: [grip_hold_1, grip_hold_2], 2: [...], 3: [...]})
with 2-3 holds of each gesture (only the samples while the gesture is held). A small personal model is
trained on them and its probabilities are mixed with the main model's (`weight`, default 0.5).

Saving a user's calibration, so the 30 s gesture step is needed only once:
    p.save_calibration("calibrations/user-A.joblib")       # after calibrate (+ calibrate_gestures)
    ...next time the band is put on:
    p.load_calibration("calibrations/user-A.joblib")
    p.calibrate(rest_signal)        # still do the quick relaxed-hand step: the band sits a bit differently
A saved calibration only works with the main model it was made with (checked when loading).
Only load calibration files the app itself wrote: they are pickle files, which can run code.
"""
import datetime
import hashlib
import os

import joblib
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from src.features.emg_features import extract_features
from src.features.emg_features_v2 import apply_calibration, calibration_stats, extract_features_v2
from src.models.classical import make_random_forest
from src.pipeline import model_fs
from src.preprocessing.windowing import ms_to_samples, sliding_windows
from src.realtime.fast_path import StreamingClassifier


class LiveFilter:
    """Causal band-pass (and optional mains notch) that keeps its state between chunks. Training used
    forward-backward filters; running each filter twice forward gives the same frequency response
    (only the phase differs, which the features do not use)."""

    def __init__(self, fs, n_channels, band=None, notch_hz=None, order=4):
        parts = []
        if band:
            parts.append(butter(order, [band[0], min(band[1], 0.45 * fs)], btype="band", fs=fs, output="sos"))
        if notch_hz:
            parts.append(tf2sos(*iirnotch(notch_hz, 30.0, fs=fs)))
        self.sos = np.vstack([p for p in parts for _ in range(2)]) if parts else None
        self.zi = np.zeros((len(self.sos), 2, n_channels)) if parts else None     # start from silence

    def __call__(self, chunk):
        if self.sos is None:
            return chunk
        out, self.zi = sosfilt(self.sos, chunk, axis=0, zi=self.zi)
        return out


def single_threaded(model):
    """Live prediction is one window at a time: starting threads on every core for each window costs far
    more than the prediction itself (measured on the 3-action model: up to 75 ms per window with all
    cores, under 20 ms with one). Predictions are the same either way."""
    for step in (getattr(model, "steps", None) and [s for _, s in model.steps]) or [model]:
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1
    return model


class GesturePredictor:
    def __init__(self, model, classes, cfg, fs=None, debounce_windows=3, rest_weight=1.0,
                 confidence_threshold=0.0, release_windows=None, confirm_windows=None, release_block=None):
        self.model, self.cfg = single_threaded(model), cfg
        self.fs = model_fs(cfg)
        if fs is not None and int(fs) != self.fs:
            raise ValueError(f"The model was trained at {self.fs} Hz but the stream is {fs} Hz. "
                             "Resample the stream or train a model on data from this device.")
        self.n_channels = len(cfg["channels"]) if cfg.get("channels") else int(cfg["n_channels"])
        self.rest = int(cfg.get("rest_label", 0))
        self.names = {int(v): k for k, v in cfg["classes"].items()}
        self.win_ms, self.hop_ms = cfg["window_ms"], cfg["hop_ms"]
        self.n = debounce_windows
        self.n_release = release_windows or debounce_windows
        self.n_confirm = {int(k): int(v) for k, v in (confirm_windows or {}).items()}
        self.block = dict(release_block) if release_block else None
        bp = cfg.get("session_bandpass") or cfg.get("bandpass")
        self.band = (bp["low"], bp["high"]) if bp else None
        self.notch_hz = cfg.get("notch_hz")
        self.classes = np.asarray(classes)
        self.personal, self.weight, self._rest_F = None, 0.0, None
        self.needs_calibration = cfg.get("normalize") == "rest"
        self.mu = self.sd = None
        self._features = ((lambda X: extract_features_v2(X, self.fs)) if cfg.get("features", "v1") == "v2"
                          else extract_features)
        self._stream = StreamingClassifier(self._proba, self._calibrated_features, self.fs,
                                           self.n_channels, self.win_ms, self.hop_ms, confidence_threshold,
                                           debounce_windows, classes, self.rest, rest_weight)
        self.reset()

    @classmethod
    def from_file(cls, path, **kw):
        b = joblib.load(path)
        p = cls(b["model"], b["classes"], b["cfg"], **kw)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        p._model_id = h.hexdigest()                  # stable fingerprint: the saved model file itself
        return p

    def reset(self):
        """Start a new stream (keeps the calibration)."""
        self._filter = self._new_filter()
        self._stream.buf = np.zeros((0, self.n_channels), dtype=np.float32)
        self._stream.n_seen = 0
        self.state, self._cand, self._count = self.rest, None, 0
        self._since_ms, self._end_ms = None, None          # when the blocking gesture started / ended

    def calibrate(self, rest_signal):
        """`rest_signal`: (n, channels), a few seconds (3-5 s is enough) of the user's relaxed hand.
        The first 0.5 s is discarded (filter start-up)."""
        X = self._windows(rest_signal)
        if len(X) < 5:
            raise ValueError("Calibration signal too short: record at least 1 s of rest (3-5 s is better).")
        F = self._features(X)
        self.mu, self.sd = calibration_stats(F)
        self._rest_F = apply_calibration(F, self.mu, self.sd) if self.needs_calibration else F

    def calibrate_gestures(self, examples, weight=0.5):
        """`examples`: {gesture_id: signal or list of signals}, each (n, channels), recorded while the
        gesture was HELD (2-3 holds of about 2 s each is enough). Rest examples are optional: the rest
        calibration is used. Every gesture the model knows must be included."""
        if self._rest_F is None:
            raise RuntimeError("Call calibrate() with relaxed hand first.")
        Fs, ys = [self._rest_F], [np.full(len(self._rest_F), self.rest)]
        for g, sigs in examples.items():
            for sig in (sigs if isinstance(sigs, (list, tuple)) else [sigs]):
                X = self._windows(sig)
                if len(X):
                    Fs.append(self._calibrated_features(X))
                    ys.append(np.full(len(X), int(g)))
        y = np.concatenate(ys)
        missing = sorted(set(self.classes.tolist()) - set(y.tolist()))
        if missing:
            raise ValueError(f"No usable example for gesture ids {missing} (each hold needs at least 1 s).")
        self.personal = single_threaded(make_random_forest(class_weight="balanced").fit(np.concatenate(Fs), y))
        self.weight = float(weight)

    @property
    def has_gesture_calibration(self):
        return self.personal is not None

    def model_id(self):
        """Fingerprint of the main model, stored with a calibration so it is never used with another model."""
        if getattr(self, "_model_id", None) is None:         # built without a file: best effort
            self._model_id = joblib.hash((self.model, self.classes.tolist(), self.cfg))
        return self._model_id

    def save_calibration(self, path):
        """Save this user's calibration (relaxed-hand reference and, if done, the personal gesture model)."""
        if self._rest_F is None:
            raise RuntimeError("Nothing to save: call calibrate() first.")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"version": 1, "model_id": self.model_id(), "mu": self.mu, "sd": self.sd,
                     "rest_F": self._rest_F, "personal": self.personal, "weight": self.weight,
                     "saved_at": datetime.datetime.now().isoformat(timespec="seconds")}, path)

    def load_calibration(self, path):
        """Load a calibration saved with save_calibration. Then call calibrate() with a few seconds of
        relaxed hand to refresh the reference for today's band position (the gesture model is kept).
        Returns {"saved_at": ..., "has_gesture_calibration": ...}."""
        c = joblib.load(path)
        if c.get("version") != 1:
            raise ValueError(f"{path}: unknown calibration format.")
        if c["model_id"] != self.model_id():
            raise ValueError(f"{path} was made with a different model. Calibrate this user again.")
        self.mu, self.sd, self._rest_F = c["mu"], c["sd"], c["rest_F"]
        self.personal = single_threaded(c["personal"]) if c["personal"] is not None else None
        self.weight = c["weight"]
        return {"saved_at": c["saved_at"], "has_gesture_calibration": c["personal"] is not None}

    def _proba(self, F):
        P = self.model.predict_proba(F)
        if self.personal is None or self.weight == 0:
            return P
        Q = np.zeros_like(P)
        cols = {int(c): i for i, c in enumerate(self.classes)}
        Q[:, [cols[int(c)] for c in self.personal.classes_]] = self.personal.predict_proba(F)
        return (1 - self.weight) * P + self.weight * Q

    def _new_filter(self):
        return LiveFilter(self.fs, self.n_channels, self.band, self.notch_hz)

    def _windows(self, signal):
        """Filter a recorded signal like the live stream, drop the 0.5 s filter start-up, cut windows."""
        x = np.asarray(signal, dtype=np.float64)
        self._check(x)
        x = self._new_filter()(x)[int(0.5 * self.fs):]
        return sliding_windows(x.astype(np.float32), ms_to_samples(self.win_ms, self.fs),
                               ms_to_samples(self.hop_ms, self.fs))

    def push(self, chunk):
        """Feed new samples (n, channels). Returns a list of gesture-change events (dicts)."""
        if self.needs_calibration and self.mu is None:
            raise RuntimeError("Call calibrate() with a few seconds of relaxed hand first.")
        chunk = np.asarray(chunk, dtype=np.float64)
        self._check(chunk)
        chunk = self._filter(chunk)
        events = []
        for t_ms, label, conf in self._stream.push_labels(chunk):
            if t_ms < 500:                # filter start-up: ignore the first 0.5 s of a new stream
                continue
            b = self.block
            if b and label == b["gesture"]:
                if self.state == b["after"] and t_ms - self._since_ms < 1000 * b.get("start_s", 0.0):
                    label = b["after"]                       # closing fist misread as spread fingers
                elif self.state == b["after"] or (self._end_ms is not None and
                                                  t_ms - self._end_ms < 1000 * b.get("end_s", 0.0)):
                    label = self.rest                        # opening hand misread as spread fingers
            if label == self._cand:
                self._count += 1
            else:
                self._cand, self._count = label, 1
            need = self.n_release if label == self.rest else self.n_confirm.get(int(label), self.n)
            if label != self.state and self._count >= need:
                if b and self.state == b["after"]:
                    self._end_ms = t_ms
                if b and label == b["after"]:
                    self._since_ms = t_ms
                self.state = label
                events.append({"gesture_id": int(label), "gesture": self.names.get(int(label), str(label)),
                               "confidence": round(float(conf), 3), "timestamp_ms": int(t_ms)})
        return events

    def _calibrated_features(self, X):
        F = self._features(X)
        return apply_calibration(F, self.mu, self.sd) if self.needs_calibration else F

    def _check(self, x):
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected shape (n, {self.n_channels}), got {x.shape}.")
