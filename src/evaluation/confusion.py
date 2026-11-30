import numpy as np
from sklearn.metrics import confusion_matrix


def confusion_table(y_true, y_pred, names=None):
    """Row-normalised confusion matrix (recall per row). Returns (matrix, labels)."""
    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    cm /= np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return cm, [names.get(int(l), str(l)) if names else str(l) for l in labels]


def most_confused_pairs(y_true, y_pred, top=5, names=None):
    """(share of true class `a` predicted as `b`, a, b), largest first."""
    cm, labels = confusion_table(y_true, y_pred, names)
    pairs = [(float(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
    return sorted(pairs, reverse=True)[:top]
