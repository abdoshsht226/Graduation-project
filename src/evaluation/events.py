"""Event-level behaviour: what the USER would experience, not just per-window accuracy.

A per-window false-activation rate of 3.6% sounds small, but a mouse works on events: how many
wrong clicks per minute while the hand is relaxed? Here the held-out predictions are replayed
through the same debouncer the real-time code uses (a gesture fires after it is predicted n
windows in a row) and events are counted per segment (one person x repetition x gesture).
"""
import numpy as np

from src.realtime.debounce import Debouncer


def brief_windows_for(window_ms, hop_ms, brief_ms=500):
    """How many windows cover a quick gesture of `brief_ms` of signal (4 for 200/100 ms, 2 for 300/150 ms)."""
    return max(1, int(round((brief_ms - window_ms) / hop_ms)) + 1)


def segment_bounds(y, groups, reps):
    """Consecutive windows of the same (person, repetition, gesture) form one segment."""
    key = np.stack([np.asarray(groups).astype(str), np.asarray(reps).astype(str), np.asarray(y).astype(str)], axis=1)
    changed = np.any(key[1:] != key[:-1], axis=1)
    starts = np.r_[0, np.where(changed)[0] + 1]
    ends = np.r_[starts[1:], len(y)]
    return list(zip(starts.tolist(), ends.tolist()))


def event_report(y_true, y_pred, groups, reps, hop_ms, debounce_list=(1, 2, 3), rest_label=0,
                 brief_windows=4, extra_rep_from=10):
    """For each debounce length n returns:
      false_per_min       : events fired while the hand was at rest, per minute of rest (all rest)
      false_per_min_calm  : same, only for the normal rest segments (repetition ids below `extra_rep_from`)
      false_per_min_long  : same, only for the extra rest segments (breaks and pauses; nan if none)
      hit_rate            : {gesture: share of its held segments in which it fired at least once}
      brief_hit_rate      : {gesture: chance that a BRIEF hold (`brief_windows` windows, about 0.5 s of signal
                            with the default windows) fires correctly}. Closer to a quick squeeze than hit_rate,
                            which is flattering because a 4 s hold has many chances to fire.
      wrong_events        : {gesture: average number of OTHER-gesture events per segment while it was held}"""
    segs = segment_bounds(y_true, groups, reps)
    report = {}
    for n in debounce_list:
        rest = {"calm": [0, 0], "long": [0, 0]}
        hits, wrong, brief = {}, {}, {}
        for a, b in segs:
            true = int(y_true[a])
            deb = Debouncer(n, rest_label)
            fired = [f for f in (deb.update(int(p)) for p in y_pred[a:b]) if f is not None]
            if true == rest_label:
                kind = "long" if reps[a] >= extra_rep_from else "calm"
                rest[kind][0] += len(fired)
                rest[kind][1] += b - a
            else:
                hits.setdefault(true, []).append(true in fired)
                wrong.setdefault(true, []).append(sum(1 for f in fired if f != true))
                if b - a >= brief_windows:
                    ok = tot = 0
                    for s in range(a, b - brief_windows + 1):
                        d = Debouncer(n, rest_label)
                        ok += true in [d.update(int(p)) for p in y_pred[s:s + brief_windows]]
                        tot += 1
                    brief.setdefault(true, []).append(ok / tot)

        def per_min(ev, w):
            return ev / (w * hop_ms / 60000.0) if w else float("nan")

        report[n] = {"false_per_min": per_min(rest["calm"][0] + rest["long"][0], rest["calm"][1] + rest["long"][1]),
                     "false_per_min_calm": per_min(*rest["calm"]),
                     "false_per_min_long": per_min(*rest["long"]),
                     "hit_rate": {g: float(np.mean(v)) for g, v in hits.items()},
                     "brief_hit_rate": {g: float(np.mean(v)) for g, v in brief.items()},
                     "wrong_events": {g: float(np.mean(v)) for g, v in wrong.items()}}
    return report
