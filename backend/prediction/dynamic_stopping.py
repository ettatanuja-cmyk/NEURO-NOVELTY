"""Dynamic stopping across genuine successive EEG stimulus-repetition groups."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List
import numpy as np

from backend.config import RuntimeSettings
from backend.preprocessing.epoching import EpochedBlock
from backend.training.metrics import softmax


@dataclass
class StoppingStep:
    trial_group: int
    predicted_stimulus: int
    confidence: float
    stability_score: float
    probabilities: List[float]
    decision: str  # CONTINUE | STOP_HIGH_CONFIDENCE | STOP_MAX_TRIALS_UNCERTAIN | STOP_MAX_TRIALS_MEDIUM


@dataclass
class DynamicStoppingResult:
    trials_used: int
    max_trials_available: int
    stopped_early: bool
    predicted_stimulus: int
    final_confidence: float
    final_probabilities: np.ndarray
    stability_score: float
    decision: str
    reason: str
    progression: List[Dict[str, Any]] = field(default_factory=list)


def run_dynamic_stopping(
    block: EpochedBlock,
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    calibration_temp: float,
    settings: RuntimeSettings,
    requested_max_trials: int | None = None,
    requested_min_trials: int | None = None,
) -> DynamicStoppingResult:
    """
    Process genuine trial groups (repetitions 1..R) in `block`.
    Never fabricates predictions: uses actual epoch logits from each repetition.
    """
    available_reps = int(np.max(block.rep_indices)) + 1 if block.rep_indices.size > 0 else 0
    max_trials = min(requested_max_trials or settings.max_trials, available_reps)
    min_trials = max(1, min(requested_min_trials or settings.min_trials, max_trials))
    stability_window = max(2, settings.stability_window)

    if available_reps == 0:
        raise ValueError("Block contains zero stimulus repetitions")

    # Precompute flash target log-odds once per genuine epoch, then reveal sequentially by repetition
    raw_logits = predict_logits_fn(block.epochs)  # (M, 2)
    flash_scores = raw_logits[:, 1] - raw_logits[:, 0]

    cum_sum = np.zeros((block.num_stimuli,), dtype=np.float64)
    cum_cnt = np.zeros((block.num_stimuli,), dtype=np.int32)
    pred_history: List[int] = []
    progression: List[Dict[str, Any]] = []

    final_probs = np.full((block.num_stimuli,), 1.0 / block.num_stimuli, dtype=np.float32)
    final_pred = 1
    final_conf = 0.0
    final_stab = 0.0
    stopped_early = False
    decision = "STOP_MAX_TRIALS_UNCERTAIN"
    reason = "Maximum trial limit reached."

    for r in range(max_trials):
        rep_mask = block.rep_indices == r
        for idx in np.where(rep_mask)[0]:
            s = int(block.stim_codes[idx])
            if 1 <= s <= block.num_stimuli:
                cum_sum[s - 1] += float(flash_scores[idx])
                cum_cnt[s - 1] += 1

        mean_scores = np.where(cum_cnt > 0, cum_sum / np.maximum(cum_cnt, 1), -10.0)
        probs = softmax(mean_scores / max(0.05, calibration_temp)).astype(np.float32)
        pred_stim = int(np.argmax(probs) + 1)
        conf = float(probs[pred_stim - 1])
        pred_history.append(pred_stim)

        # Prediction stability: fraction of recent steps matching current top class
        recent = pred_history[-stability_window:]
        consistent_recent = all(p == pred_stim for p in recent) and len(recent) >= stability_window
        overall_consistency = float(sum(1 for p in pred_history if p == pred_stim) / len(pred_history))
        stability_score = round(overall_consistency if consistent_recent else overall_consistency * 0.65, 4)

        trials_so_far = r + 1
        step_decision = "CONTINUE"

        if trials_so_far >= min_trials and conf >= settings.confidence_high and consistent_recent:
            step_decision = "STOP_HIGH_CONFIDENCE"
            stopped_early = trials_so_far < max_trials
            decision = step_decision
            reason = (
                f"Early stopping at trial {trials_so_far}/{max_trials}: confidence {conf:.2%} >= "
                f"{settings.confidence_high:.0%} and prediction remained stable for {stability_window} consecutive trial groups."
            )
            progression.append({
                "trial_group": trials_so_far,
                "predicted_stimulus": pred_stim,
                "confidence": round(conf, 4),
                "stability_score": stability_score,
                "probabilities": [round(float(x), 4) for x in probs],
                "decision": step_decision,
            })
            final_probs, final_pred, final_conf, final_stab = probs, pred_stim, conf, stability_score
            break

        if trials_so_far == max_trials:
            if conf >= settings.confidence_high and consistent_recent:
                step_decision = "STOP_HIGH_CONFIDENCE"
                reason = f"Reached high confidence ({conf:.2%}) at maximum trial {trials_so_far}."
            elif conf >= settings.confidence_medium:
                step_decision = "STOP_MAX_TRIALS_MEDIUM"
                reason = (
                    f"Reached max trial limit ({max_trials}) with medium confidence ({conf:.2%}); "
                    f"escalation to confirmation/safety review required."
                )
            else:
                step_decision = "STOP_MAX_TRIALS_UNCERTAIN"
                reason = (
                    f"Reached max trial limit ({max_trials}) with low confidence ({conf:.2%} < "
                    f"{settings.confidence_medium:.0%}); rejecting uncertain prediction."
                )
            decision = step_decision

        progression.append({
            "trial_group": trials_so_far,
            "predicted_stimulus": pred_stim,
            "confidence": round(conf, 4),
            "stability_score": stability_score,
            "probabilities": [round(float(x), 4) for x in probs],
            "decision": step_decision,
        })
        final_probs, final_pred, final_conf, final_stab = probs, pred_stim, conf, stability_score

    return DynamicStoppingResult(
        trials_used=len(progression),
        max_trials_available=available_reps,
        stopped_early=stopped_early,
        predicted_stimulus=final_pred,
        final_confidence=round(final_conf, 4),
        final_probabilities=final_probs,
        stability_score=round(final_stab, 4),
        decision=decision,
        reason=reason,
        progression=progression,
    )
