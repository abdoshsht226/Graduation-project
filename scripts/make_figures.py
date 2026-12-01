"""Figures for the report and the discussion, saved as PNG in docs/figures/.

    python -m scripts.make_figures

Figures 1 and 8 are computed from the data and the saved model (needs data/raw and
results/action_model.joblib). The others plot numbers measured earlier with the scripts named in each
figure's note (see docs/results_mendeley.md); re-run those scripts and update RESULTS if the model changes.
Colors: every gesture keeps one color in every figure (rest gray, grip blue, abduction orange,
adduction aqua); the first three hues are the reference palette's first slots, which are colorblind-safe
together.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "docs/figures"
SURFACE, TEXT, TEXT2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8f8e87", "#e6e5e0"
GESTURE_COLOR = {"rest": "#a8a79f", "grip": "#2a78d6", "abduction": "#eb6834", "adduction": "#1baf7a"}
LABEL = {"rest": "Rest (relaxed)", "grip": "Grip (fist)", "abduction": "Abduction (spread)",
         "adduction": "Adduction (together)"}
ACTIONS = ["grip", "abduction", "adduction"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200,
})

# Numbers measured with the code in this repository (sources in each figure's note).
RESULTS = {
    # all ten gestures, richer features + rest calibration + RF (select_gestures / improve_experiments)
    "ranking": {"extension": 0.92, "flexion": 0.92, "rest": 0.75, "ulnar deviation": 0.68,
                "radial deviation": 0.64, "grip": 0.61, "supination": 0.59, "abduction": 0.43,
                "adduction": 0.42, "pronation": 0.41},
    # train_actions on the gesture-set configs: window recall and window false activation
    "sets": [("Rest + grip", {"rest": 0.964, "grip": 0.920}, 3.6),
             ("Rest + grip + abduction", {"rest": 0.922, "grip": 0.842, "abduction": 0.905}, 7.8),
             ("Rest + grip + adduction", {"rest": 0.863, "grip": 0.830, "adduction": 0.826}, 13.7),
             ("All three actions", {"rest": 0.860, "grip": 0.804, "abduction": 0.630, "adduction": 0.669}, 14.0)],
    # train_actions --config configs/actions_mendeley.yaml (50 Hz filter, 1000 Hz like the band, 300 ms windows), rows = true
    "confusion": [[0.86, 0.03, 0.01, 0.10], [0.05, 0.83, 0.04, 0.08],
                  [0.03, 0.02, 0.64, 0.31], [0.09, 0.07, 0.15, 0.69]],
    # same run, rest_weight 1.0: n -> (false events/min at rest, quick catch grip/abd/add)
    "debounce": {1: (19.4, [0.85, 0.69, 0.77]), 2: (11.4, [0.80, 0.60, 0.62]), 3: (5.6, [0.0, 0.0, 0.0])},
    # train_actions --config configs/click_only_xrest_mendeley.yaml: rest_weight -> (false/min, quick grip)
    "click_tradeoff": {2: {1.0: (1.2, 0.35), 0.5: (1.8, 0.50), 0.3: (2.9, 0.62), 0.2: (4.2, 0.70), 0.1: (7.1, 0.81)},
                       3: {1.0: (0.7, 0.26), 0.5: (1.1, 0.42), 0.3: (1.7, 0.54), 0.2: (2.3, 0.62), 0.1: (4.2, 0.76)}},
    # gesture_calibration_eval (300 ms windows, n = 3): weight -> (accuracy, false events/min, recall grip/abd/add)
    "calibration": {0.0: (0.756, 5.6, [0.83, 0.64, 0.69]), 0.3: (0.816, 3.8, [0.89, 0.72, 0.75]),
                    0.5: (0.842, 3.3, [0.92, 0.78, 0.74]), 0.7: (0.836, 3.1, [0.92, 0.81, 0.69]),
                    1.0: (0.818, 3.5, [0.90, 0.81, 0.64])},
    # window_sweep --config configs/actions_mendeley.yaml (1000 Hz, hop = half the window, n = 3):
    # window ms -> (earliest fire ms, accuracy, false events/min at rest, recall rest/grip/abd/add)
    "windows": {100: (200, 0.734, 17.2, [0.849, 0.789, 0.639, 0.657]),
                150: (300, 0.735, 12.8, [0.840, 0.803, 0.631, 0.668]),
                200: (400, 0.741, 9.5, [0.860, 0.804, 0.630, 0.669]),
                300: (600, 0.756, 5.6, [0.864, 0.826, 0.640, 0.695]),
                400: (800, 0.757, 5.2, [0.854, 0.824, 0.653, 0.695])},
    # 200 ms (before) vs 300 ms (now), n = 3, 1000 Hz. train_actions + gesture_calibration_eval (weight 0.5)
    "old_new": {
        "acts_ms": (400, 600),
        "accuracy": (0.741, 0.756), "accuracy_cal": (0.832, 0.842),
        "false": (9.5, 5.6), "false_cal": (4.7, 3.3),
        "recall": ([0.804, 0.630, 0.669], [0.826, 0.640, 0.695]),          # grip / abd / add
        "wrong": ([0.54, 1.16, 0.89], [0.32, 0.89, 0.56]),                # other-gesture actions per hold
        "quick": ([0.78, 0.60, 0.58], [0.0, 0.0, 0.0]),                   # quick 0.5 s squeeze caught
        "hold": ([0.89, 0.84, 0.91], [0.90, 0.84, 0.93]),                 # whole hold fired at least once
        "model_mb": (93, 57), "decision_ms": (8.3, 8.4),
    },
}


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8, color=MUTED, ha="left", va="bottom")


def legend_gestures(ax, names, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=GESTURE_COLOR[n]) for n in names]
    ax.legend(handles, [LABEL[n] for n in names], **kw)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", path)


def bar_end_labels(ax, bars, fmt="{:.2f}", horizontal=False):
    for b in bars:
        if horizontal:
            ax.annotate(fmt.format(b.get_width()), (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT2)
        else:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=TEXT2)


# ---------------------------------------------------------------- 1. what the signal looks like
def fig_raw_emg(person=3):
    from src.datasets.mendeley import GESTURES, REP_START_S, SLOT_S, _read_session
    from src.preprocessing.filters import bandpass
    data, fs = _read_session(f"data/raw/ckwc76xr2z-2/sEMG-dataset/filtered/mat/{person}_filtered.mat", "mat", {})
    names = ["rest"] + ACTIONS
    segs = []
    for n in names:
        t0 = REP_START_S[1] + GESTURES.index(n) * SLOT_S + 2
        segs.append(bandpass(data[int((t0 - 1) * fs):int((t0 + 3) * fs)], fs, 20, 450)[fs:3 * fs])
    lim = np.abs(np.concatenate(segs)).max() * 1.05
    fig, axes = plt.subplots(4, 4, figsize=(11, 6), sharex=True, sharey=True)
    t = np.arange(2 * fs) / fs
    for j, (n, x) in enumerate(zip(names, segs)):
        for ch in range(4):
            ax = axes[ch, j]
            ax.plot(t, x[:, ch], color=GESTURE_COLOR[n], linewidth=0.6)
            ax.set_ylim(-lim, lim)
            ax.grid(False)
            ax.tick_params(left=False, labelleft=False)
            if ch == 0:
                ax.set_title(LABEL[n], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"Ch {ch + 1}", rotation=0, ha="right", va="center")
            if ch == 3:
                ax.set_xlabel("seconds")
    fig.suptitle("What the model sees: 2 s of muscle signal, 4 channels (same scale in every panel)",
                 x=0.01, ha="left", fontweight="bold")
    note(fig, f"Mendeley person {person}, cycle 2, band-passed 20-450 Hz. Each gesture changes how strong each channel is.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "01_raw_emg.png")


# ---------------------------------------------------------------- 2. why these gestures
def fig_ranking():
    r = sorted(RESULTS["ranking"].items(), key=lambda kv: kv[1])
    wrist = {"extension", "flexion", "ulnar deviation", "radial deviation", "supination", "pronation"}
    colors = [GESTURE_COLOR.get(n, "#d6d5cf") if n not in wrist else "#d6d5cf" for n, _ in r]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.barh([n.capitalize() for n, _ in r], [v for _, v in r], height=0.6, color=colors)
    bar_end_labels(ax, bars, horizontal=True)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Recall on people not seen in training (share of the gesture's windows recognized)")
    ax.grid(axis="y", visible=False)
    ax.set_title("All 10 gestures: the best ones move the wrist, which moves the cursor")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#d6d5cf")] + \
              [plt.Rectangle((0, 0), 1, 1, color=GESTURE_COLOR[n]) for n in ["rest"] + ACTIONS]
    ax.legend(handles, ["Wrist or forearm movement (not usable)"] + [LABEL[n] for n in ["rest"] + ACTIONS],
              loc="lower right", fontsize=8)
    note(fig, "10-gesture model, Random Forest, richer features + rest calibration, accuracy 0.636. Gray gestures move the wrist.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "02_gesture_ranking.png")


# ---------------------------------------------------------------- 3. gesture sets
def fig_sets():
    sets = RESULTS["sets"]
    fig, axes = plt.subplots(1, len(sets), figsize=(12, 3.8), sharey=True)
    for ax, (title, rec, fa) in zip(axes, sets):
        names = list(rec)
        bars = ax.bar(range(len(names)), [rec[n] for n in names], width=0.55,
                      color=[GESTURE_COLOR[n] for n in names])
        bar_end_labels(ax, bars)
        ax.set_xticks(range(len(names)), [n.capitalize() for n in names], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.6, 3.6)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=10)
        ax.text(0.5, -0.2, f"rest windows read as a gesture: {fa:.1f}%", transform=ax.transAxes,
                ha="center", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("Recall (people not seen in training)")
    fig.suptitle("More gestures = more confusion: each added gesture lowers the others", x=0.01, ha="left",
                 fontweight="bold")
    note(fig, "train_actions on each gesture-set config. Window level, 200 ms windows.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, "03_gesture_sets.png")


# ---------------------------------------------------------------- 4. confusion matrix
def fig_confusion():
    cm = np.array(RESULTS["confusion"])
    names = ["rest"] + ACTIONS
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > 0.5 else TEXT)
    ax.set_xticks(range(4), [LABEL[n] for n in names], rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(4), [LABEL[n] for n in names], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True gesture")
    ax.set_title("Three actions: spread and together fingers get swapped")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.set_label("Share of the true gesture's windows")
    note(fig, "Each row sums to 1. 32% of abduction windows are read as adduction. People not seen in training.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "04_confusion_three_actions.png")


# ---------------------------------------------------------------- 5. waiting longer
def fig_debounce():
    d = RESULTS["debounce"]
    ns = sorted(d)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
    bars = a1.bar([f"n = {n}\n(~{300 + 150 * (n - 1)} ms)" for n in ns], [d[n][0] for n in ns], width=0.5,
                  color="#a8a79f")
    bar_end_labels(a1, bars, fmt="{:.1f}")
    a1.set_ylabel("Wrong actions per minute, hand relaxed")
    a1.grid(axis="x", visible=False)
    a1.set_title("Fewer false actions when waiting longer")
    w = 0.25
    for k, g in enumerate(ACTIONS):
        b = a2.bar(np.arange(len(ns)) + (k - 1) * (w + 0.02), [d[n][1][k] for n in ns], width=w,
                   color=GESTURE_COLOR[g])
        bar_end_labels(a2, b)
    a2.set_xticks(range(len(ns)), [f"n = {n}" for n in ns])
    a2.set_ylim(0, 1.05)
    a2.set_ylabel("Quick ~0.5 s gesture recognized")
    a2.grid(axis="x", visible=False)
    a2.set_title("...but quick gestures are missed")
    legend_gestures(a2, ACTIONS, loc="upper right", fontsize=8)
    note(fig, "Three-action model, 300 ms windows, 150 ms hop. n = predictions in a row before an action fires; the delay is one 300 ms "
              "window plus (n-1) x 150 ms.\nAt n = 3 (0.6 s) a 0.5 s squeeze is too short to fire: gestures must be held a little longer.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "05_debounce_three_actions.png")


# ---------------------------------------------------------------- 6. sensitivity trade-off
def fig_tradeoff():
    d = RESULTS["click_tradeoff"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    styles = {2: ("#eb6834", "n = 2 (~300 ms)"), 3: ("#2a78d6", "n = 3 (~400 ms)")}
    for n, pts in d.items():
        ws = sorted(pts, reverse=True)
        x, y = [pts[w][0] for w in ws], [pts[w][1] for w in ws]
        ax.plot(x, y, color=styles[n][0], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=styles[n][1])
        if n == 3:
            for w, xi, yi in zip(ws, x, y):
                ax.annotate(f"weight {w}", (xi, yi), xytext=(-6, 8), textcoords="offset points",
                            ha="right", fontsize=8, color=TEXT2)
    ax.set_xlabel("False clicks per minute while the hand is relaxed (lower is better)")
    ax.set_ylabel("Quick ~0.5 s fist recognized (higher is better)")
    ax.set_xlim(-0.3, 8)
    ax.set_ylim(0, 1)
    ax.set_title("The sensitivity setting trades missed clicks for false clicks")
    ax.legend(loc="lower right")
    note(fig, "Click-only model with extra rest data. Lower rest weight = more sensitive. Best corner: top left.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "06_sensitivity_tradeoff.png")


# ---------------------------------------------------------------- 7. gesture calibration
def fig_calibration():
    c = RESULTS["calibration"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.5, 0.8, 1.2]})
    w = 0.36
    for k, (wt, lab) in enumerate([(0.0, "Without"), (0.5, "With")]):
        vals = c[wt][2]
        b = a1.bar(np.arange(3) + (k - 0.5) * (w + 0.02), vals, width=w,
                   color=[GESTURE_COLOR[g] for g in ACTIONS], alpha=0.45 if k == 0 else 1.0)
        bar_end_labels(a1, b)
    a1.set_xticks(range(3), [LABEL[g] for g in ACTIONS], fontsize=8)
    a1.set_ylim(0, 1.2)
    a1.set_ylabel("Share of gesture windows recognized")
    a1.grid(axis="x", visible=False)
    a1.set_title("Gestures recognized")
    a1.legend([plt.Rectangle((0, 0), 1, 1, color=TEXT2, alpha=0.45), plt.Rectangle((0, 0), 1, 1, color=TEXT2)],
              ["Without gesture calibration (pale)", "With (solid)"], loc="upper center", ncol=2, fontsize=8)
    b = a2.bar(["Without", "With"], [c[0.0][1], c[0.5][1]], width=0.5, color=["#d6d5cf", "#a8a79f"])
    bar_end_labels(a2, b, fmt="{:.1f}")
    a2.set_ylabel("False actions per minute (relaxed)")
    a2.grid(axis="x", visible=False)
    a2.set_title("False actions down 40%")
    ws = sorted(c)
    a3.plot(ws, [c[x][0] for x in ws], color="#2a78d6", linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    a3.annotate("default 0.5", (0.5, c[0.5][0]), xytext=(0, 10), textcoords="offset points", ha="center",
                fontsize=8, color=TEXT2)
    a3.set_xlabel("Personal model weight\n(0 = main model only, 1 = personal only)")
    a3.set_ylabel("Accuracy")
    a3.set_ylim(0.7, 0.86)
    a3.set_title("Mixing both models works best")
    fig.suptitle("About 16 s of gesture calibration per new user: accuracy 0.76 -> 0.84", x=0.01, ha="left",
                 fontweight="bold")
    note(fig, "scripts/gesture_calibration_eval.py. Each test person never seen by the main model; calibrated on their first repetition, tested on the other four. n = 3.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, "07_gesture_calibration.png")


# ---------------------------------------------------------------- 8. live playback
def fig_live(person=3):
    from scripts.demo_predict import expected
    from src.datasets.mendeley import GESTURES, REP_START_S, SLOT_S, _read_session
    from src.realtime.stream_sim import replay
    from src.preprocessing.filters import resample
    from src.serving.gesture_predictor import GesturePredictor
    data, fs0 = _read_session(f"data/raw/ckwc76xr2z-2/sEMG-dataset/filtered/mat/{person}_filtered.mat", "mat", {})
    start = REP_START_S[1] + GESTURES.index("grip") * SLOT_S - 2
    end = REP_START_S[1] + (GESTURES.index("adduction") + 1) * SLOT_S
    dur = end - start

    def run(gesture_cal):
        p = GesturePredictor.from_file("results/action_model.joblib")
        x, fs = (data, fs0) if fs0 == p.fs else (resample(data, fs0, p.fs), p.fs)   # play at the band's rate
        cal0 = REP_START_S[0] + 1
        p.calibrate(x[int(cal0 * fs):int((cal0 + 4) * fs)])
        if gesture_cal:
            p.calibrate_gestures({g: x[int((REP_START_S[0] + GESTURES.index(n) * SLOT_S + 1) * fs):
                                       int((REP_START_S[0] + GESTURES.index(n) * SLOT_S + 5) * fs)]
                                  for n, g in p.cfg["classes"].items() if g != p.rest})
        names = {v: k for k, v in p.cfg["classes"].items()}
        spans, state, t_prev = [], "rest", 0.0
        for chunk in replay(x[int(start * fs):int(end * fs)], fs):
            for e in p.push(chunk):
                t = e["timestamp_ms"] / 1000
                spans.append((t_prev, t, state))
                state, t_prev = names[e["gesture_id"]], t
        spans.append((t_prev, dur, state))
        return spans

    truth, t_prev, prev = [], 0.0, expected(0, start)
    for t in np.arange(0, dur, 0.05):
        g = expected(t, start)
        if g != prev:
            truth.append((t_prev, t, prev))
            t_prev, prev = t, g
    truth.append((t_prev, dur, prev))
    rows = [("What the person did", truth), ("Model, rest calibration only", run(False)),
            ("Model, + gesture calibration", run(True))]
    fig, ax = plt.subplots(figsize=(12, 2.9))
    for i, (_, spans) in enumerate(rows):
        for a, b, g in spans:
            ax.barh(i, max(b - a - 0.04, 0.02), left=a, height=0.62, color=GESTURE_COLOR.get(g, "#ffffff"))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, dur)
    ax.set_xlabel("seconds (played back in 20 ms chunks, as the band would stream)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Live prediction on one recorded session: the fist is found, spread vs together flickers")
    legend_gestures(ax, ["rest"] + ACTIONS, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, fontsize=8)
    note(fig, f"Mendeley person {person} (in the training data). Each bar = the gesture the app is told is active. One person only: on average gesture calibration\n"
              "helps (figure 7), but for this person it flickers more between spread and together. True 'rest' includes releasing the gesture.")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "08_live_playback.png")


# ---------------------------------------------------------------- 9. window length
def fig_windows():
    d = RESULTS["windows"]
    ws = sorted(d)
    labels = [f"{w} ms\nacts at {d[w][0]}" for w in ws]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(ws))
    for k, g in enumerate(["rest"] + ACTIONS):
        a1.plot(x, [d[w][3][k] for w in ws], marker="o", lw=2, ms=6, color=GESTURE_COLOR[g], label=LABEL[g])
    a1.plot(x, [d[w][1] for w in ws], marker="s", lw=2, ms=6, color=TEXT, ls="--", label="Accuracy (all)")
    a1.set_xticks(x, labels, fontsize=8)
    a1.set_xlabel("Window length")
    a1.set_ylim(0.5, 1.0)
    a1.set_ylabel("Share recognized (people never seen)")
    a1.set_title("Longer windows help accuracy only a little")
    a1.legend(loc="lower right", fontsize=8, ncol=2)
    i = ws.index(300)
    bars = a2.bar(x, [d[w][2] for w in ws], width=0.55,
                  color=[GESTURE_COLOR["grip"] if k == i else "#a8a79f" for k in range(len(ws))])
    bar_end_labels(a2, bars, fmt="{:.1f}")
    a2.set_xticks(x, labels, fontsize=8)
    a2.set_xlabel("Window length")
    a2.set_ylabel("False actions per minute (relaxed)")
    a2.grid(axis="x", visible=False)
    a2.set_title("...but cut false actions a lot, at the cost of speed")
    note(fig, "scripts/window_sweep.py, three-action model at 1000 Hz (the band's rate), hop = half the window, 3 windows in a row "
              "before acting.\nBlue = current setting (300 ms). 'acts at' = earliest time (ms) an action can fire after the gesture starts.")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "09_window_length.png")


# ---------------------------------------------------------------- 10. how windows set the reaction time
def fig_window_timing():
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    settings = [("Before: 200 ms windows, a new one every 100 ms", 200, 100),
                ("Now: 300 ms windows, a new one every 150 ms", 300, 150)]
    for ax, (title, win, hop) in zip(axes, settings):
        ax.axvspan(0, 1000, color=GESTURE_COLOR["grip"], alpha=0.08, lw=0)
        ax.axvspan(0, 500, ymin=0.0, ymax=0.12, color=GESTURE_COLOR["grip"], alpha=0.55, lw=0)
        ax.text(250, 0.25, "a quick 0.5 s squeeze", ha="center", va="center", fontsize=8, color=SURFACE)
        for k in range(3):
            end = win + k * hop
            y = 3 - k
            ax.barh(y, win, left=end - win, height=0.62, color=GESTURE_COLOR["grip"], alpha=0.35 + 0.2 * k,
                    edgecolor=SURFACE, linewidth=2)
            ax.text(end - win / 2, y, f"window {k + 1}: grip", ha="center", va="center", fontsize=8, color=TEXT)
        fire = win + 2 * hop
        ax.axvline(fire, color=TEXT, lw=1.5, ls="--")
        ax.annotate(f"click fires at {fire} ms\n(3 windows in a row agree)", (fire, 3.4), xytext=(8, 0),
                    textcoords="offset points", fontsize=8.5, color=TEXT, va="center")
        verdict = "caught" if fire <= 500 else "too short: ignored"
        ax.annotate(f"0.5 s squeeze: {verdict}", (max(500, fire), 0.25), xytext=(8, 0), textcoords="offset points",
                    fontsize=8.5, va="center", color=TEXT2)
        ax.set_ylim(0, 3.9)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlim(-50, 1000)
    axes[-1].set_xlabel("time after the gesture starts (ms); shaded = the user is making a grip")
    fig.suptitle("How the window sets the reaction time", x=0.01, ha="left", fontweight="bold")
    note(fig, "Each decision uses one window of signal. A window counts only once it is entirely inside the gesture. "
              "The click fires when 3 windows in a row say grip: window + 2 hops.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "10_window_timing.png")


# ---------------------------------------------------------------- 11. old (200 ms) vs new (300 ms)
def fig_old_vs_new():
    d = RESULTS["old_new"]
    OLD, NEW = "#c9c8c1", "#52514e"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))

    def pair(ax, labels, old, new, title, ylabel, fmt="{:.2f}", ylim=None, better=None):
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2 - 0.01, old, width=w, color=OLD, label="Before (200 ms)")
        b2 = ax.bar(x + w / 2 + 0.01, new, width=w, color=NEW, label="Now (300 ms)")
        bar_end_labels(ax, b1, fmt=fmt)
        bar_end_labels(ax, b2, fmt=fmt)
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        if ylim:
            ax.set_ylim(*ylim)
        if better:
            ax.text(0.99, 0.98, better, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)

    pair(axes[0, 0], ["Main model", "+ gesture\ncalibration"], [d["false"][0], d["false_cal"][0]],
         [d["false"][1], d["false_cal"][1]], "False clicks: about 40% fewer", "per minute, hand relaxed",
         fmt="{:.1f}", ylim=(0, 11.5), better="lower is better")
    pair(axes[0, 1], ["Main model", "+ gesture\ncalibration"], [d["accuracy"][0], d["accuracy_cal"][0]],
         [d["accuracy"][1], d["accuracy_cal"][1]], "Accuracy: slightly higher", "share of windows right",
         fmt="{:.3f}", ylim=(0.6, 0.9), better="higher is better")
    gl = [LABEL[g] for g in ACTIONS]
    gl = ["Grip", "Abduction", "Adduction"]
    pair(axes[0, 2], gl, d["wrong"][0], d["wrong"][1], "Wrong actions while holding a gesture",
         "other-gesture actions per hold", ylim=(0, 1.35), better="lower is better")

    ax = axes[1, 0]
    x = np.arange(3)
    w = 0.36
    for k, (vals, alpha, lab) in enumerate([(d["recall"][0], 0.4, "Before"), (d["recall"][1], 1.0, "Now")]):
        b = ax.bar(x + (k - 0.5) * (w + 0.02), vals, width=w, color=[GESTURE_COLOR[g] for g in ACTIONS], alpha=alpha)
        bar_end_labels(ax, b)
    ax.set_xticks(x, gl, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of gesture windows recognized", fontsize=8.5)
    ax.set_title("Each gesture recognized a bit more", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=TEXT2, alpha=0.4), plt.Rectangle((0, 0), 1, 1, color=TEXT2)],
              ["Before (pale)", "Now (solid)"], loc="upper center", ncol=2, fontsize=8)

    ax = axes[1, 1]
    b = ax.barh(["Before (200 ms)", "Now (300 ms)"], d["acts_ms"], color=[OLD, NEW], height=0.5)
    for bar in b:
        ax.annotate(f"acts at {bar.get_width():.0f} ms", (0, bar.get_y() + bar.get_height() / 2),
                    xytext=(8, 0), textcoords="offset points", va="center", ha="left", fontsize=8.5,
                    color=TEXT if bar.get_width() < 500 else SURFACE)
    ax.axvline(500, color=GESTURE_COLOR["abduction"], lw=1.5, ls="--")
    ax.text(490, 1.45, "a quick 0.5 s squeeze ends here", fontsize=8, color=TEXT2, ha="right")
    ax.set_xlim(0, 750)
    ax.set_ylim(-0.5, 1.7)
    ax.set_xlabel("earliest time a click fires after the gesture starts (ms)", fontsize=8.5)
    ax.set_title("The cost: clicks come 0.2 s later", fontsize=10)
    ax.grid(axis="y", visible=False)

    pair(axes[1, 2], gl, d["hold"][0], d["hold"][1], "Held gestures: still caught",
         "share of holds that fired", ylim=(0, 1.15), better="higher is better")
    axes[1, 2].text(0.5, -0.24, f"Quick 0.5 s squeeze caught: before {d['quick'][0][0]:.2f} / {d['quick'][0][1]:.2f} / "
                    f"{d['quick'][0][2]:.2f}, now 0 (too short)", transform=axes[1, 2].transAxes, ha="center",
                    fontsize=8, color=TEXT2)

    handles = [plt.Rectangle((0, 0), 1, 1, color=OLD), plt.Rectangle((0, 0), 1, 1, color=NEW)]
    fig.legend(handles, ["Before: 200 ms windows", "Now: 300 ms windows"], loc="upper right", ncol=2, fontsize=9,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("Old vs new: 200 ms windows vs 300 ms windows", x=0.01, ha="left", fontweight="bold")
    note(fig, f"Three-action model at 1000 Hz, people never seen in training, 3 windows in a row before acting. Same speed on the computer "
              f"(about {d['decision_ms'][0]} ms per decision); model file {d['model_mb'][0]} MB -> {d['model_mb'][1]} MB.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94), h_pad=3)
    save(fig, "11_old_vs_new_window.png")


def main():
    fig_ranking()
    fig_sets()
    fig_confusion()
    fig_debounce()
    fig_tradeoff()
    fig_calibration()
    fig_windows()
    fig_window_timing()
    fig_old_vs_new()
    if os.path.exists("data/raw/ckwc76xr2z-2"):
        fig_raw_emg()
        if os.path.exists("results/action_model.joblib"):
            fig_live()
    else:
        print("data/raw not found: skipped figures 1 and 8")


if __name__ == "__main__":
    main()
