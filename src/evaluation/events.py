"""Event-level behaviour: what the USER would experience, not just per-window accuracy.

A per-window false-activation rate of 3.6% sounds small, but a mouse works on events: how many
wrong clicks per minute while the hand is relaxed? Here the held-out predictions are replayed
through the same debouncer the real-time code uses (a gesture fires after it is predicted n
windows in a row) and events are counted per segment (one person x repetition x gesture).
"""
import numpy as np

from src.realtime.debounce import Debouncer


def segment_bounds(y, groups, reps):
    """Consecutive windows of the same (person, repetition, gesture) form one segment."""
    key = np.stack([np.asarray(groups).astype(str), np.asarray(reps).astype(str), np.asarray(y).astype(str)], axis=1)
    changed = np.any(key[1:] != key[:-1], axis=1)
    starts = np.r_[0, np.where(changed)[0] + 1]
    ends = np.r_[starts[1:], len(y)]
    return list(zip(starts.tolist(), ends.tolist()))


def event_report(y_true, y_pred, groups, reps, hop_ms, debounce_list=(1, 2, 3), rest_label=0):
    """For each debounce length n returns:
      false_per_min : events fired while the hand was at rest, per minute of rest
      hit_rate      : {gesture: share of its segments in which that gesture fired at least once}
      wrong_events  : {gesture: average number of OTHER-gesture events per segment while it was held}"""
    segs = segment_bounds(y_true, groups, reps)
    report = {}
    for n in debounce_list:
        rest_events, rest_windows, hits, wrong = 0, 0, {}, {}
        for a, b in segs:
            true = int(y_true[a])
            deb = Debouncer(n, rest_label)
            fired = [f for f in (deb.update(int(p)) for p in y_pred[a:b]) if f is not None]
            if true == rest_label:
                rest_events += len(fired)
                rest_windows += b - a
            else:
                hits.setdefault(true, []).append(true in fired)
                wrong.setdefault(true, []).append(sum(1 for f in fired if f != true))
        minutes = rest_windows * hop_ms / 60000.0
        report[n] = {"false_per_min": rest_events / minutes if minutes else float("nan"),
                     "hit_rate": {g: float(np.mean(v)) for g, v in hits.items()},
                     "wrong_events": {g: float(np.mean(v)) for g, v in wrong.items()}}
    return report
