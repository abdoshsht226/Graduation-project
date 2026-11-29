import numpy as np


def apply_rejection(proba, threshold, rest_label=0, classes=None):
    """If the top class probability is below `threshold`, output rest (do nothing)."""
    classes = np.arange(proba.shape[1]) if classes is None else np.asarray(classes)
    pred = classes[proba.argmax(axis=1)]
    return np.where(proba.max(axis=1) < threshold, rest_label, pred)
