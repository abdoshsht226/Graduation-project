import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def per_class_recall(y_true, y_pred):
    return {c: float(np.mean(y_pred[y_true == c] == c)) for c in np.unique(y_true)}


def summary(y_true, y_pred):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "per_class_recall": per_class_recall(y_true, y_pred)}


def latency_ms(t_gesture_onset_ms, t_output_ms):
    """Time from gesture onset to model output. TODO: measure on real recordings."""
    return float(t_output_ms - t_gesture_onset_ms)


__all__ = ["summary", "per_class_recall", "confusion_matrix", "latency_ms"]
