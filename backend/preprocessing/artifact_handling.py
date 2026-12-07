"""Artifact handling and outlier detection for EEG signals and epochs."""
from __future__ import annotations

from typing import Tuple
import numpy as np


def clean_continuous_signal(signal: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf and remove per-channel DC offset (common average/mean removal)."""
    sig = np.nan_to_num(np.asarray(signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Remove per-channel DC offset
    sig = sig - np.mean(sig, axis=-1, keepdims=True)
    return sig


def handle_epoch_outliers(
    epochs: np.ndarray,
    z_threshold: float = 6.0,
    clip_outliers: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect and optionally winsorize extreme amplitude artifacts per epoch.
    Returns (cleaned_epochs, valid_mask).
    """
    arr = np.asarray(epochs, dtype=np.float32)
    if arr.size == 0:
        return arr, np.zeros((0,), dtype=bool)

    # Compute per-channel robust scale across epochs
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    epoch_ptp = np.ptp(flat, axis=-1)  # (N, C)
    med = np.median(epoch_ptp, axis=0, keepdims=True)
    mad = np.median(np.abs(epoch_ptp - med), axis=0, keepdims=True) + 1e-6
    z_scores = (epoch_ptp - med) / (1.4826 * mad)
    outlier_mask = np.max(z_scores, axis=1) > z_threshold

    if clip_outliers:
        # Soft-clip extreme samples using per-epoch channel std without dropping trial structure
        ch_std = np.std(arr, axis=-1, keepdims=True) + 1e-6
        ch_mean = np.mean(arr, axis=-1, keepdims=True)
        limit = z_threshold * ch_std
        arr = np.clip(arr, ch_mean - limit, ch_mean + limit)

    valid_mask = ~outlier_mask
    return arr.astype(np.float32), valid_mask
