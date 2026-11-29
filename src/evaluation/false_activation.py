import numpy as np


def false_activation_rate(y_true, y_pred, rest_label=0):
    """Fraction of truly-rest windows where a gesture was predicted. Use data of NORMAL arm
    activity (typing, reaching, idle) labelled rest to make this meaningful."""
    rest = y_true == rest_label
    return float(np.mean(y_pred[rest] != rest_label)) if rest.any() else float("nan")


def false_activations_per_minute(y_true, y_pred, hop_ms, rest_label=0):
    rest = y_true == rest_label
    minutes = rest.sum() * hop_ms / 60000.0
    return float(np.sum(y_pred[rest] != rest_label) / minutes) if minutes > 0 else float("nan")
