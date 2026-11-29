"""What the desktop/web apps call. TODO: load a trained model from results/ and expose it
(simple function call first; HTTP/WebSocket only if the apps need it)."""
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
