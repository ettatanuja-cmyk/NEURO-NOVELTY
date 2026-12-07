"""Stimulus-locked ERP epoch extraction and baseline correction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.dataset.mat_loader import ExtractedBlock


@dataclass
class EpochedBlock:
    subject_id: str
    source_file: str
    block_index: int
    target_stimulus: Optional[int]
    num_stimuli: int
    # Epochs for each flash in the block: shape (M, C, T)
    epochs: np.ndarray
    # Stimulus code (1..K) for each flash
    stim_codes: np.ndarray
    # Repetition index (0..R-1) for each occurrence of that stimulus
    rep_indices: np.ndarray
    # Binary ERP target label (1 if stim_code == target_stimulus else 0), -1 if unknown
    erp_labels: np.ndarray


def extract_block_epochs(
    signal: np.ndarray,
    blocks: List[ExtractedBlock],
    subject_id: str,
    source_file: str,
    num_stimuli: int,
    orig_fs: float = 500.0,
    target_fs: float = 125.0,
    baseline_sec: float = 0.2,
    post_sec: float = 0.6,
) -> List[EpochedBlock]:
    """
    Extract stimulus-locked ERP epochs from preprocessed signal (at target_fs).
    Each flash index in `blocks` (recorded at orig_fs) is scaled to target_fs.
    Default [-0.2s, +0.6s] at 125 Hz -> 100 samples per epoch (25 baseline + 75 post).
    """
    scale = target_fs / orig_fs
    pre_samples = int(round(baseline_sec * target_fs))
    post_samples = int(round(post_sec * target_fs))
    epoch_len = pre_samples + post_samples
    n_channels, n_time = signal.shape

    results: List[EpochedBlock] = []
    for blk in blocks:
        rep_counter: Dict[int, int] = {}
        ep_list: List[np.ndarray] = []
        stim_list: List[int] = []
        rep_list: List[int] = []
        lbl_list: List[int] = []

        for sample_idx, stim_code in blk.stimulus_events:
            if stim_code < 1 or stim_code > num_stimuli:
                continue
            center = int(round(sample_idx * scale))
            start = center - pre_samples
            end = center + post_samples
            if start < 0 or end > n_time:
                continue

            ep = signal[:, start:end].astype(np.float32)
            if ep.shape[1] != epoch_len:
                continue

            # Baseline correction using [-baseline_sec, 0]
            if pre_samples > 0:
                base = np.mean(ep[:, :pre_samples], axis=-1, keepdims=True)
                ep = ep - base

            rep_idx = rep_counter.get(stim_code, 0)
            rep_counter[stim_code] = rep_idx + 1

            ep_list.append(ep)
            stim_list.append(stim_code)
            rep_list.append(rep_idx)
            if blk.target_stimulus is not None:
                lbl_list.append(1 if stim_code == blk.target_stimulus else 0)
            else:
                lbl_list.append(-1)

        if ep_list:
            results.append(
                EpochedBlock(
                    subject_id=subject_id,
                    source_file=source_file,
                    block_index=blk.block_index,
                    target_stimulus=blk.target_stimulus,
                    num_stimuli=num_stimuli,
                    epochs=np.stack(ep_list, axis=0),
                    stim_codes=np.asarray(stim_list, dtype=np.int32),
                    rep_indices=np.asarray(rep_list, dtype=np.int32),
                    erp_labels=np.asarray(lbl_list, dtype=np.int32),
                )
            )
    return results
