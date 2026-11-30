"""Combines a fast and a slow StreamingClassifier. For a single saved model, the app should use
src/serving/gesture_predictor.py (loads the model, calibration, filtering, gesture-change events)."""
from src.realtime.fast_path import StreamingClassifier


class InferenceService:
    def __init__(self, fast: StreamingClassifier, slow: StreamingClassifier = None):
        self.fast, self.slow = fast, slow

    def push(self, chunk):
        """EMG chunk (n, ch) -> list of Prediction events from both paths."""
        events = self.fast.push(chunk)
        if self.slow is not None:
            events += self.slow.push(chunk)
        return events
