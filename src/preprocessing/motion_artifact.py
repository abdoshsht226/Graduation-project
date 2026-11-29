"""[CORE, later] Clean EMG while the arm is moving.

TODO: needs our own recordings with motion (public datasets are mostly static).
Options to try: higher high-pass cutoff, IMU-informed gating, adaptive filtering.
"""


def reduce_motion_artifact(emg, imu=None):
    raise NotImplementedError
