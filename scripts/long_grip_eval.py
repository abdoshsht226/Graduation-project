"""Can a SHORT grip be a left click and a LONG grip be scroll? Tested on real recordings.

    python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml
    python -m scripts.long_grip_eval --config configs/actions_long_grip.yaml --segment-start 0.5

The model predicts rest / grip / abduction. The app turns that into actions with one rule:
  - grip becomes active, and ends before `long_s`        -> left click (when it ends)
  - grip stays active for `long_s`                        -> scroll from then on, until grip ends (no click)
  - abduction becomes active                              -> right click
Leave-people-out (same 5 folds as training). For every test person, cycles 1-4 are played back window by
window like the live predictor (300 ms windows, 150 ms hop, `--debounce` windows in a row before a change):
  rest   : 10 s of relaxed hand                                   -> nothing should happen
  long   : 2 s rest, the real 6 s grip hold, 1.5 s after it        -> scroll; no left or right click
           (only 1.5 s after the hold: later, many people already prepare the next prompted gesture, which is
           spread fingers, so a 'right click' there says more about the protocol than about the model)
  short  : 2 s rest, the first 1.0 s (or 1.5 s) of a real grip hold, then rest (signals joined)
                                                                     -> one left click, no scroll
  spread : 2 s rest (after grip), the real 10 s abduction hold      -> right click, no grip action
Times are from the protocol's prompt, so a '1.0 s' short grip includes the person's reaction time: the
fist itself lasts less. Cycle 0 is the calibration: relaxed hand, and (optional) the 30 s gesture calibration.

Fixes for the start of a grip (see docs/long_grip_scroll.md):
  --segment-start S : train from S seconds after the prompt instead of 1.0, so the model also learns the
                      closing fist (the dataset's default skips the first second)
  decision rules (all measured in one run, on the same predictions):
     plain      : the most likely gesture each window
     steady     : once grip is the window label, it stays grip while its probability is >= 0.3
                  (a short dip cannot split one grip into two)
     steady+block: steady, and for 0.6 s after grip becomes active 'spread fingers' is read as grip
                  (the closing fist cannot fire a right click), and while grip is active or within 1.0 s
                  after it ends, 'spread fingers' is read as rest (the OPENING hand looks like spread
                  fingers and would otherwise fire a right click on every release)
"""
import argparse
import json
import os

import numpy as np
import yaml

from src.datasets.mendeley import GESTURES, REP_START_S, SLOT_S, _read_session
from src.features.emg_features_v2 import apply_calibration, calibration_stats
from src.models.classical import make_random_forest
from src.pipeline import model_fs
from src.preprocessing.filters import bandpass, notch, resample
from src.preprocessing.windowing import ms_to_samples, sliding_windows
from src.training.experiment import feature_function, load_features, model_factory
from src.training.splits import leave_subjects_out_splits

LONG_S = (1.0, 1.25, 1.5)            # how long grip must last to become scroll
SHORT_S = (1.0, 1.5)                 # short grips: seconds of grip signal after the prompt
# (stay, block at grip start s, block after grip end s, windows in a row to report a RETURN to rest,
#  windows in a row to report SPREAD FINGERS)
RULES = {"plain": (None, 0.0, 0.0, None, None), "block": (None, 0.6, 1.0, None, None),
         "block+release2": (None, 0.6, 1.0, 2, None), "block+release1": (None, 0.6, 1.0, 1, None),
         "block+spread5": (None, 0.6, 1.0, None, 5), "block+release2+spread5": (None, 0.6, 1.0, 2, 5),
         "steady+block+release2+spread5": (0.3, 0.6, 1.0, 2, 5),
         "steady+block+release1+spread5": (0.3, 0.6, 1.0, 1, 5)}


def session(cfg, person):
    variant, fmt = cfg.get("variant", "filtered"), cfg.get("format", "mat")
    x, fs = _read_session(os.path.join(cfg["root"], "sEMG-dataset", variant, fmt, f"{person}_{variant}.{fmt}"), fmt, cfg)
    x = x[:, cfg["channels"]] if cfg.get("channels") else x
    if cfg.get("session_bandpass"):
        x = bandpass(x, fs, **cfg["session_bandpass"])
    fs2 = model_fs(cfg)
    x = resample(x, int(fs), int(fs2)) if fs2 != fs else x
    if cfg.get("notch_hz"):
        x = notch(x, fs2, cfg["notch_hz"])
    return x.astype(np.float32), fs2


def states(P, classes, t, n=3, rest=0, stay=None, block_s=0.0, release_s=0.0, n_off=None, n_spread=None,
           grip=1, spread=2):
    """Window labels -> reported changes [(time, new_state)], like the live predictor (n windows in a row),
    with the optional 'steady' and 'block' rules."""
    gi = int(np.where(classes == grip)[0][0])
    state, cand, count, out, prev, grip_since, grip_end = rest, None, 0, [], None, None, None
    for tt, p in zip(t, P):
        lab = int(classes[int(np.argmax(p))])
        if stay is not None and prev == grip and p[gi] >= stay:
            lab = grip
        if lab == spread and state == grip and block_s and tt - grip_since < block_s:
            lab = grip                                   # closing fist misread as spread fingers
        elif lab == spread and release_s and (state == grip or (grip_end is not None and tt - grip_end < release_s)):
            lab = rest                                   # opening hand misread as spread fingers
        prev = lab
        cand, count = (cand, count + 1) if lab == cand else (lab, 1)
        need = n_off if (n_off and lab == rest) else n         # a return to rest may be reported sooner
        if n_spread and lab == spread:
            need = n_spread                                    # spread fingers must last longer (no closing-fist right click)
        if lab != state and count >= need:
            if state == grip:
                grip_end = float(tt)
            state = lab
            grip_since = float(tt) if lab == grip else None
            out.append((float(tt), state))
    return out


def actions(changes, end, long_s, grip=1, spread=2):
    """App rule -> [(time, action)] with action in left_click / scroll_start / right_click, plus scroll time."""
    acts, scroll_s = [], 0.0
    timeline = changes + [(end, -1)]
    for (t0, s), (t1, _) in zip(timeline[:-1], timeline[1:]):
        if s == grip:
            if t1 - t0 >= long_s:
                acts.append((t0 + long_s, "scroll_start"))
                scroll_s += t1 - (t0 + long_s)
            else:
                acts.append((t1, "left_click"))
        elif s == spread:
            acts.append((t0, "right_click"))
    return acts, scroll_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/long_grip_eval.json")
    ap.add_argument("--debounce", type=int, default=3, help="windows in a row before a change is reported")
    ap.add_argument("--segment-start", type=float, default=None,
                    help="train from this many seconds after the prompt (default: the config's, 1.0)")
    ap.add_argument("--calibration", default="0,0.5", help="gesture calibration weights to test")
    ap.add_argument("--release-rest", default=None,
                    help="e.g. 6.2,7.2: also train on these seconds after each 6 s hold as REST (the opening hand)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.segment_start is not None:
        cfg["segment_start_s"] = a.segment_start
    if a.release_rest:
        cfg["release_rest"] = [float(v) for v in a.release_rest.split(",")]
    ids = {k: int(v) for k, v in cfg["classes"].items()}
    G, S = ids["grip"], ids["abduction"]
    F, y, groups, reps = load_features(cfg)
    feats = feature_function(cfg)
    factory = model_factory(cfg)
    weights = [float(w) for w in a.calibration.split(",")]
    keys = [(w, r, L) for w in weights for r in RULES for L in LONG_S]
    agg = {k: {"rest_s": 0.0, "rest_actions": 0, "long_n": 0, "long_scroll": 0, "long_click": 0, "long_right": 0,
               "long_scroll_frac": [], "long_scroll_latency": [], "spread_n": 0, "spread_right": 0,
               "spread_grip_action": 0, "short_len": [], "click_delay": [], "right_delay": [], "long_right_t": [],
               **{f"short{d}_{m}": 0 for d in SHORT_S for m in ("n", "click", "scroll", "nothing", "right")}}
           for k in keys}
    for fold, (tr, te) in enumerate(leave_subjects_out_splits(groups, 5)):
        model = factory().fit(F[tr], y[tr])
        classes = model.classes_
        cols = {int(c): i for i, c in enumerate(classes)}
        for person in sorted(set(groups[te]), key=int):
            x, fs = session(cfg, person)
            win, hop = ms_to_samples(cfg["window_ms"], fs), ms_to_samples(cfg["hop_ms"], fs)
            seg = lambda t0, t1: x[int(t0 * fs):int(t1 * fs)]
            mu, sd = calibration_stats(feats(sliding_windows(seg(REP_START_S[0] + 1, REP_START_S[0] + 5), win, hop)))
            cal = np.where((groups == person) & (reps == 0))[0]
            personal = make_random_forest(class_weight="balanced").fit(F[cal], y[cal])

            def proba(sig, w):
                X = sliding_windows(sig, win, hop)
                Fc = apply_calibration(feats(X), mu, sd)
                P = model.predict_proba(Fc)
                if w > 0:
                    Q = np.zeros_like(P)
                    Q[:, [cols[int(c)] for c in personal.classes_]] = personal.predict_proba(Fc)
                    P = (1 - w) * P + w * Q
                return P, (np.arange(len(X)) * hop + win) / fs

            for rep in range(1, len(REP_START_S)):
                r0 = REP_START_S[rep]
                g0 = r0 + GESTURES.index("grip") * SLOT_S
                b0 = r0 + GESTURES.index("abduction") * SLOT_S
                rest_sig = seg(r0 + 6, r0 + 10)
                streams = {"rest": (seg(r0, r0 + SLOT_S), None), "long": (seg(g0 - 2, g0 + 7.5), 2.0),
                           "spread": (seg(b0 - 2, b0 + 10), 2.0)}
                for d in SHORT_S:
                    streams[f"short{d}"] = (np.concatenate([rest_sig[:2 * fs], seg(g0, g0 + d), rest_sig[:2 * fs]]), 2.0)
                for w in weights:
                    cache = {name: proba(sig, w) for name, (sig, _) in streams.items()}
                    for rname, (stay, block, release, n_off, n_spread) in RULES.items():
                        chs = {name: states(P, classes, t, a.debounce, ids["rest"], stay, block, release, n_off,
                                            n_spread, G, S)
                               for name, (P, t) in cache.items()}
                        for L in LONG_S:
                            A = agg[(w, rname, L)]
                            for name, (sig, cue) in streams.items():
                                acts, scroll_s = actions(chs[name], len(sig) / fs, L, G, S)
                                kinds = [k for _, k in acts]
                                if name == "rest":
                                    A["rest_s"] += len(sig) / fs
                                    A["rest_actions"] += len(acts)
                                elif name == "long":
                                    A["long_n"] += 1
                                    A["long_scroll"] += "scroll_start" in kinds
                                    A["long_click"] += "left_click" in kinds
                                    A["long_right"] += "right_click" in kinds
                                    A["long_right_t"] += [tt - cue for tt, k in acts if k == "right_click"][:1]
                                    A["long_scroll_frac"].append(scroll_s / 6.0)
                                    st = [tt for tt, k in acts if k == "scroll_start"]
                                    if st:
                                        A["long_scroll_latency"].append(st[0] - cue)
                                elif name == "spread":
                                    A["spread_n"] += 1
                                    A["spread_right"] += "right_click" in kinds
                                    A["right_delay"] += [tt - cue for tt, k in acts if k == "right_click"][:1]
                                    A["spread_grip_action"] += any(k in ("left_click", "scroll_start") for k in kinds)
                                else:
                                    A[f"{name}_n"] += 1
                                    A[f"{name}_click"] += kinds.count("left_click") == 1 and "scroll_start" not in kinds
                                    A[f"{name}_scroll"] += "scroll_start" in kinds
                                    A[f"{name}_nothing"] += not any(k in ("left_click", "scroll_start") for k in kinds)
                                    A[f"{name}_right"] += "right_click" in kinds
                                    if name == f"short{SHORT_S[-1]}":
                                        A["click_delay"] += [tt - cue for tt, k in acts if k == "left_click"][:1]
                                    if name == f"short{SHORT_S[-1]}" and L == LONG_S[0]:
                                        A["short_len"] += [b - c for (c, s), (b, _) in
                                                           zip(chs[name], chs[name][1:] + [(len(sig) / fs, -1)]) if s == G]
        print(f"  fold {fold + 1}/5 done", flush=True)
    rows = []
    for (w, rname, L), A in agg.items():
        r = {"segment_start_s": cfg.get("segment_start_s", 1.0), "release_rest": cfg.get("release_rest"),
             "debounce": a.debounce, "gesture_calibration": w,
             "rule": rname, "long_s": L, "false_actions_per_min": A["rest_actions"] / (A["rest_s"] / 60),
             "long_grip_scrolls": A["long_scroll"] / A["long_n"], "long_grip_also_clicks": A["long_click"] / A["long_n"],
             "long_grip_right_click": A["long_right"] / A["long_n"],
             "scroll_share_of_hold": float(np.mean(A["long_scroll_frac"])),
             "scroll_starts_after_prompt_s": float(np.median(A["long_scroll_latency"])) if A["long_scroll_latency"] else None,
             "spread_right_click": A["spread_right"] / A["spread_n"], "spread_grip_action": A["spread_grip_action"] / A["spread_n"]}
        if A["right_delay"]:
            r["right_click_after_prompt_s"] = float(np.median(A["right_delay"]))
        if A["long_right_t"]:
            r["long_grip_right_click_times_s"] = [round(float(v), 2) for v in A["long_right_t"]]
        if A["click_delay"]:
            r["short_click_after_prompt_s"] = float(np.median(A["click_delay"]))
        if A["short_len"]:
            r["short_grip_seen_s_p10_p50_p90"] = [float(v) for v in np.percentile(A["short_len"], [10, 50, 90])]
        for d in SHORT_S:
            n = A[f"short{d}_n"]
            for m in ("click", "scroll", "nothing", "right"):
                r[f"short{d}_{m}"] = A[f"short{d}_{m}"] / n
        rows.append(r)
    print(f"\ntrained from {cfg.get('segment_start_s', 1.0)} s after the prompt, release as rest: "
          f"{cfg.get('release_rest')}, n = {a.debounce}")
    print("cal rule          long | false/min | LONG: scroll click right | "
          + " | ".join(f"SHORT {d}s: click scroll none right" for d in SHORT_S) + " | SPREAD: right grip")
    for r in rows:
        print(f"{r['gesture_calibration']:3.1f} {r['rule']:13s} {r['long_s']:4.2f} | {r['false_actions_per_min']:8.1f} |"
              f"       {r['long_grip_scrolls']:5.2f} {r['long_grip_also_clicks']:5.2f} {r['long_grip_right_click']:5.2f} | "
              + " | ".join(f"           {r[f'short{d}_click']:5.2f} {r[f'short{d}_scroll']:6.2f} {r[f'short{d}_nothing']:4.2f} "
                           f"{r[f'short{d}_right']:5.2f}" for d in SHORT_S)
              + f" |        {r['spread_right_click']:5.2f} {r['spread_grip_action']:4.2f}"
              + f" | click at {r.get('short_click_after_prompt_s', float('nan')):.2f} s"
              + f" | right click at {r.get('right_click_after_prompt_s', float('nan')):.2f} s")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
