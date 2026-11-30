"""Turns a stream of (time, gesture label) into actions: left click, right click, scroll.

The ML model only says WHICH gesture is active. Here, behaviour comes from the editable mapping:
  press -> fired ONCE, immediately, when the gesture starts (instant actions: clicks)
  hold  -> fired on every update while the gesture is held (amount = gain * imu_dy; scroll)
  short -> fired when the gesture is released before `long_press_ms`   (optional, duration-based)
  long  -> fired once when the gesture has been held for `long_press_ms` (optional, duration-based)
Use `press` when every action must happen at the start of the gesture. 'short' can only fire on
release, because until then we do not know it is not a long press.
`release_ms` ignores brief dropouts of the label so one flickering window doesn't split a press.
"""


class ActionEngine:
    def __init__(self, action_map, id_to_name, long_press_ms=500, release_ms=100,
                 scroll_gain=1.0, rest_label=0):
        self.map, self.names = action_map, id_to_name
        self.long_ms, self.release_ms, self.gain, self.rest = long_press_ms, release_ms, scroll_gain, rest_label
        self.cur = None
        self.t_start = 0
        self.long_fired = False
        self._off_since = None

    def _behaviour(self, label):
        return self.map.get(self.names.get(label), {})

    def update(self, label, t_ms, imu_dy=0.0):
        """Returns a list of events: {"action": str, "amount": float (scroll only)}."""
        events = []
        if self.cur is not None:
            if label == self.cur:
                self._off_since = None
            else:
                if self._off_since is None:
                    self._off_since = t_ms
                if t_ms - self._off_since >= self.release_ms:
                    beh = self._behaviour(self.cur)
                    if "short" in beh and not self.long_fired:
                        events.append({"action": beh["short"]})
                    self.cur, self._off_since = None, None
        if self.cur is None and label != self.rest and label in self.names:
            self.cur, self.t_start, self.long_fired, self._off_since = label, t_ms, False, None
            if "press" in self._behaviour(label):
                events.append({"action": self._behaviour(label)["press"]})
        if self.cur is not None and self._off_since is None:
            beh = self._behaviour(self.cur)
            if "long" in beh and not self.long_fired and t_ms - self.t_start >= self.long_ms:
                events.append({"action": beh["long"]})
                self.long_fired = True
            if "hold" in beh:
                events.append({"action": beh["hold"], "amount": self.gain * imu_dy})
        return events
