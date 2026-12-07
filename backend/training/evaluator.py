"""Model evaluation across epoch-level ERP detection and block-level command recognition."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Tuple
import numpy as np

from backend.preprocessing.epoching import EpochedBlock
from backend.training.metrics import compute_classification_metrics, fit_temperature_and_conformal, softmax


def block_command_logits(
    blocks: List[EpochedBlock],
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    max_reps: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute per-block command logits by accumulating ERP target log-odds across stimulus flashes.
    Returns (cmd_logits [B, K], true_targets_zero_idx [B], total_inference_ms).
    """
    logits_list: List[np.ndarray] = []
    targets_list: List[int] = []
    # Batched forward pass across all blocks for speed
    t0 = time.perf_counter()
    ep_batches: List[np.ndarray] = []
    stim_batches: List[np.ndarray] = []
    block_meta: List[Tuple[int, int, int]] = []  # (start_idx, end_idx, num_stimuli)
    offset = 0

    for blk in blocks:
        if blk.target_stimulus is None:
            continue
        if max_reps is not None:
            mask = blk.rep_indices < max_reps
            ep = blk.epochs[mask]
            stims = blk.stim_codes[mask]
        else:
            ep = blk.epochs
            stims = blk.stim_codes
        if ep.shape[0] == 0:
            continue
        ep_batches.append(ep)
        stim_batches.append(stims)
        block_meta.append((offset, offset + ep.shape[0], blk.num_stimuli))
        offset += ep.shape[0]
        targets_list.append(blk.target_stimulus - 1)

    if not ep_batches:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64), 0.0

    all_ep = np.concatenate(ep_batches, axis=0)
    # Chunked batched inference to bound memory
    raw_chunks = [predict_logits_fn(all_ep[i:i + 2048]) for i in range(0, all_ep.shape[0], 2048)]
    all_raw = np.concatenate(raw_chunks, axis=0)
    all_scores = all_raw[:, 1] - all_raw[:, 0]

    for blk_idx, (s_idx, e_idx, n_stim) in enumerate(block_meta):
        flash_scores = all_scores[s_idx:e_idx]
        stims = stim_batches[blk_idx]
        cmd_score = np.zeros((n_stim,), dtype=np.float32)
        for s in range(1, n_stim + 1):
            s_mask = stims == s
            if np.any(s_mask):
                cmd_score[s - 1] = float(np.mean(flash_scores[s_mask]))
            else:
                cmd_score[s - 1] = -10.0
        logits_list.append(cmd_score)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.stack(logits_list, axis=0), np.asarray(targets_list, dtype=np.int64), elapsed_ms


def evaluate_model(
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_blocks: List[EpochedBlock],
    test_blocks: List[EpochedBlock],
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    num_stimuli: int,
) -> Dict[str, Any]:
    # 1. Epoch-level ERP binary evaluation
    t0 = time.perf_counter()
    ep_logits = predict_logits_fn(X_test)
    ep_inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))
    ep_preds = np.argmax(ep_logits, axis=1)
    ep_metrics = compute_classification_metrics(y_test, ep_preds, labels=[0, 1])

    # 2. Temperature scaling + Conformal calibration on validation blocks
    val_cmd_logits, val_targets, _ = block_command_logits(val_blocks, predict_logits_fn)
    cal_temp, q_hat = fit_temperature_and_conformal(val_cmd_logits, val_targets, alpha=0.10)

    # 3. Block-level command recognition evaluation on held-out test blocks
    test_cmd_logits, test_targets, blk_total_ms = block_command_logits(test_blocks, predict_logits_fn)
    blk_inf_ms = blk_total_ms / max(1, len(test_targets))
    if len(test_targets) > 0:
        cal_probs = softmax(test_cmd_logits / cal_temp, axis=1)
        cmd_preds = np.argmax(cal_probs, axis=1)
        cmd_metrics = compute_classification_metrics(
            test_targets,
            cmd_preds,
            labels=list(range(num_stimuli)),
        )
    else:
        cmd_metrics = compute_classification_metrics(np.array([]), np.array([]))

    return {
        "epoch_metrics": ep_metrics,
        "command_metrics": cmd_metrics,
        "calibration_temp": cal_temp,
        "conformal_q_hat": q_hat,
        "epoch_inference_ms": round(ep_inf_ms, 4),
        "block_inference_ms": round(blk_inf_ms, 4),
    }
