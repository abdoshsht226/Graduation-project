def replay(signal, fs, chunk_ms=20):
    """Replay a recorded (n, ch) signal as a live stream of chunks."""
    step = max(1, int(round(fs * chunk_ms / 1000)))
    for i in range(0, len(signal), step):
        yield signal[i:i + step]
