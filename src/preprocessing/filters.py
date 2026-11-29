from fractions import Fraction
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, resample_poly


def bandpass(signal, fs, low=20.0, high=450.0, order=4):
    """Band-pass along time axis. `high` is clipped below Nyquist (matters at low fs)."""
    high = min(high, 0.45 * fs)
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=0)


def notch(signal, fs, f0=50.0, q=30.0):
    """Remove mains hum (50 or 60 Hz depending on country)."""
    b, a = iirnotch(f0, q, fs=fs)
    return filtfilt(b, a, signal, axis=0)


def resample(signal, fs_in, fs_out):
    frac = Fraction(fs_out, fs_in).limit_denominator(1000)
    return resample_poly(signal, frac.numerator, frac.denominator, axis=0)
