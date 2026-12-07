"""Bandpass, notch filtering, and anti-aliased downsampling for EEG signals."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, filtfilt


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 500.0,
    low_hz: float = 1.0,
    high_hz: float = 15.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter along the time axis (axis=-1)."""
    sig = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    low = max(1e-4, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    if low >= high:
        raise ValueError(f"Invalid bandpass range: {low_hz}-{high_hz} Hz at fs={fs} Hz")
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    # Ensure signal is long enough for sosfiltfilt padlen
    if sig.shape[-1] <= 3 * (2 * order + 1):
        return sig.astype(np.float32)
    filtered = sosfiltfilt(sos, sig, axis=-1)
    return filtered.astype(np.float32)


def notch_filter(
    signal: np.ndarray,
    fs: float = 500.0,
    notch_hz: float = 60.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Zero-phase IIR notch filter for line noise removal."""
    sig = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    if notch_hz <= 0 or notch_hz >= nyq:
        return sig.astype(np.float32)
    b, a = iirnotch(notch_hz / nyq, quality_factor)
    if sig.shape[-1] <= 12:
        return sig.astype(np.float32)
    return filtfilt(b, a, sig, axis=-1).astype(np.float32)


def downsample_signal(
    signal: np.ndarray,
    orig_fs: float = 500.0,
    target_fs: float = 125.0,
) -> np.ndarray:
    """Anti-aliased polyphase resampling along time axis."""
    if abs(orig_fs - target_fs) < 1e-6:
        return np.asarray(signal, dtype=np.float32)
    up = int(round(target_fs))
    down = int(round(orig_fs))
    g = math.gcd(up, down)
    up //= g
    down //= g
    res = resample_poly(np.asarray(signal, dtype=np.float64), up, down, axis=-1)
    return res.astype(np.float32)
