import numpy as np
from src.models.rest_rejection import apply_rejection


def test_rest_weight_and_threshold_shift_decisions():
    P = np.array([[0.6, 0.4], [0.9, 0.1], [0.45, 0.55]])        # columns: rest, gesture
    cls = np.array([0, 1])
    assert list(apply_rejection(P, 0.0, 0, cls)) == [0, 0, 1]
    assert list(apply_rejection(P, 0.0, 0, cls, rest_weight=0.5)) == [1, 0, 1]   # favours gestures
    assert list(apply_rejection(P, 0.7, 0, cls)) == [0, 0, 0]                    # low confidence -> rest


def test_streaming_classifier_uses_same_rest_weight_rule():
    from src.realtime.fast_path import StreamingClassifier
    P = np.array([[0.6, 0.4]])
    cls = np.array([0, 1])
    for w, expected in ((1.0, 0), (0.5, 1)):
        sc = StreamingClassifier(lambda F: P, lambda X: X.reshape(len(X), -1), 100, 1, 100, 100,
                                 confidence_threshold=0.0, classes=cls, rest_weight=w)
        (_, label, conf), = sc.push_labels(np.zeros((10, 1)))
        assert label == expected == apply_rejection(P, 0.0, 0, cls, rest_weight=w)[0]
        assert conf == P[0, expected]
