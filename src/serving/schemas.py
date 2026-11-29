from dataclasses import dataclass, asdict


@dataclass
class Prediction:
    gesture_id: int
    confidence: float
    timestamp_ms: int

    def to_dict(self):
        return asdict(self)
