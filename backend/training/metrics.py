"""Evaluation metrics, temperature calibration, and conformal prediction sets."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[int] | None = None,
) -> Dict[str, Any]:
    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "confusion_matrix": [],
            "support": 0,
        }
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "support": int(len(y_true)),
    }


def fit_temperature_and_conformal(
    block_logits: np.ndarray,
    block_targets_zero_idx: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float]:
    """
    Fit temperature scaling T > 0 on validation block command logits via NLL minimization,
    and compute split-conformal quantile q_hat (1 - alpha) on nonconformity scores (1 - P_true).
    """
    if len(block_logits) == 0:
        return 1.0, 0.90

    def nll(temp: float) -> float:
        probs = softmax(block_logits / max(0.05, temp), axis=1)
        p_true = np.clip(probs[np.arange(len(block_targets_zero_idx)), block_targets_zero_idx], 1e-7, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.15, 8.0), method="bounded")
    best_temp = float(res.x) if res.success else 1.0

    cal_probs = softmax(block_logits / best_temp, axis=1)
    p_true = cal_probs[np.arange(len(block_targets_zero_idx)), block_targets_zero_idx]
    nonconf = 1.0 - p_true
    n = len(nonconf)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / max(1, n))
    q_hat = float(np.quantile(nonconf, q_level))
    return round(best_temp, 4), round(q_hat, 4)


def conformal_prediction_set(
    probs: np.ndarray,
    q_hat: float,
    num_stimuli: int,
) -> List[int]:
    """Return 1-indexed stimulus IDs whose nonconformity score <= q_hat."""
    pset = [i + 1 for i in range(num_stimuli) if (1.0 - float(probs[i])) <= q_hat]
    if not pset:
        pset = [int(np.argmax(probs) + 1)]
    return pset


def predictive_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(p * np.log(p)))
