import numpy as np


def apply_rejection(proba, threshold, rest_label=0, classes=None, rest_weight=1.0):
    """Turn probabilities into labels with two ways to tune the trade-off between missed gestures
    and false events:
      rest_weight < 1 multiplies the rest probability, which favours gestures (more detections,
        more false events); rest_weight > 1 does the opposite.
      threshold: if the predicted class has probability below it, output rest (do nothing)."""
    classes = np.arange(proba.shape[1]) if classes is None else np.asarray(classes)
    weighted = proba.copy()
    rest_col = np.where(classes == rest_label)[0]
    if len(rest_col):                                   # no rest class: rest_weight has nothing to scale
        weighted[:, int(rest_col[0])] *= rest_weight
    k = weighted.argmax(axis=1)
    pred = classes[k]
    conf = proba[np.arange(len(proba)), k]
    return np.where(conf < threshold, rest_label, pred)
