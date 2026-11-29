class Debouncer:
    """Emit a gesture only after it is predicted `n` times in a row; emit once until it changes."""

    def __init__(self, n=2, rest_label=0):
        self.n, self.rest, self._last, self._count, self._fired = n, rest_label, None, 0, False

    def update(self, label):
        if label == self._last:
            self._count += 1
        else:
            self._last, self._count, self._fired = label, 1, False
        if label != self.rest and self._count >= self.n and not self._fired:
            self._fired = True
            return label
        return None
