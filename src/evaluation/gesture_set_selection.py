def select_gesture_library(recall_per_class, min_recall=0.90, rest_label=0):
    """Gestures the app may offer: those whose cross-subject recall meets the threshold."""
    return sorted(int(c) for c, r in recall_per_class.items() if c != rest_label and r >= min_recall)
