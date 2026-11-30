from src.serving.action_engine import ActionEngine

MAP = {"grip": {"short": "left_click", "long": "right_click"}, "spread": {"hold": "scroll"}}
NAMES = {1: "grip", 2: "spread"}


def run(seq, **kw):
    e = ActionEngine(MAP, NAMES, long_press_ms=500, release_ms=kw.get("release_ms", 0), scroll_gain=2.0)
    out = []
    for t, label, dy in seq:
        out += [(t, ev) for ev in e.update(label, t, dy)]
    return out


def test_short_press_is_left_click_on_release():
    out = run([(0, 0, 0), (100, 1, 0), (200, 1, 0), (300, 0, 0), (400, 0, 0)])
    assert [ev["action"] for _, ev in out] == ["left_click"] and out[0][0] == 300


def test_long_press_is_right_click_once_and_no_left():
    seq = [(0, 0, 0)] + [(t, 1, 0) for t in range(100, 900, 100)] + [(900, 0, 0), (1000, 0, 0)]
    acts = [ev["action"] for _, ev in run(seq)]
    assert acts == ["right_click"]


def test_scroll_uses_imu_and_stops_at_rest():
    out = run([(0, 0, 5), (100, 2, 1.0), (200, 2, -0.5), (300, 0, 3.0)])
    assert [ev["amount"] for _, ev in out] == [2.0, -1.0]


def test_brief_dropout_does_not_split_a_press():
    seq = [(0, 0, 0), (100, 1, 0), (150, 0, 0), (200, 1, 0), (300, 1, 0), (400, 0, 0), (600, 0, 0)]
    assert [ev["action"] for _, ev in run(seq, release_ms=100)] == ["left_click"]


def test_press_fires_immediately_once():
    amap = {"grip": {"press": "left_click"}}
    e = ActionEngine(amap, {1: "grip"}, release_ms=0)
    out = []
    for t, label in [(0, 0), (100, 1), (150, 1), (200, 1), (250, 0)]:
        out += [(t, ev["action"]) for ev in e.update(label, t)]
    assert out == [(100, "left_click")]          # at the first window of the gesture, never again


def test_switching_gestures_fires_each_press_and_scroll_uses_imu():
    amap = {"grip": {"press": "left_click"}, "abduction": {"press": "right_click"},
            "adduction": {"hold": "scroll"}}
    e = ActionEngine(amap, {1: "grip", 2: "abduction", 3: "adduction"}, release_ms=0, scroll_gain=2.0)
    out = []
    for t, label, dy in [(0, 0, 0), (100, 1, 0), (200, 0, 0), (300, 2, 0), (400, 0, 0),
                         (500, 3, 1.0), (600, 3, -1.0), (700, 0, 5.0)]:
        out += e.update(label, t, dy)
    assert [ev["action"] for ev in out] == ["left_click", "right_click", "scroll", "scroll"]
    assert [ev["amount"] for ev in out[2:]] == [2.0, -2.0]
