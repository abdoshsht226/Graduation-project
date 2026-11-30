import numpy as np
from src.evaluation.events import event_report, segment_bounds


def test_segments_split_on_person_rep_or_gesture_change():
    y = np.array([0, 0, 0, 1, 1, 0, 0])
    g = np.array(["A", "A", "A", "A", "A", "B", "B"], dtype=object)
    r = np.array([1, 1, 1, 1, 1, 1, 1])
    assert segment_bounds(y, g, r) == [(0, 3), (3, 5), (5, 7)]


def test_event_report_counts_false_events_hits_and_debounce():
    # rest segment (10 windows of 100 ms) with one 1-window blip and one 2-window blip; then a held gesture 1
    y_true = np.array([0] * 10 + [1] * 6)
    y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1])
    g = np.array(["A"] * 16, dtype=object)
    r = np.array([1] * 16)
    rep = event_report(y_true, y_pred, g, r, hop_ms=100, debounce_list=(1, 2))
    minutes = 10 * 100 / 60000
    assert abs(rep[1]["false_per_min"] - 2 / minutes) < 1e-6      # both blips fire with n=1
    assert abs(rep[2]["false_per_min"] - 1 / minutes) < 1e-6      # only the 2-window blip fires with n=2
    assert rep[2]["hit_rate"][1] == 1.0 and rep[2]["wrong_events"][1] == 0.0


def test_brief_hit_rate_and_calm_vs_long_rest():
    # one calm rest segment (rep 1) and one long rest segment (rep 11), then a held gesture
    y_true = np.array([0] * 4 + [0] * 4 + [1] * 6)
    y_pred = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    g = np.array(["A"] * 14, dtype=object)
    r = np.array([1] * 4 + [11] * 4 + [1] * 6)
    rep = event_report(y_true, y_pred, g, r, hop_ms=100, debounce_list=(2,), brief_windows=4)[2]
    assert rep["false_per_min_calm"] > 0 and rep["false_per_min_long"] == 0
    assert abs(rep["brief_hit_rate"][1] - 2 / 3) < 1e-9     # starts 0: no, 1: yes, 2: yes
