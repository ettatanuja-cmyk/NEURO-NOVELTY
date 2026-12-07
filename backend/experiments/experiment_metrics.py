"""Metric computations for Experiments A, B, C, and D."""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import time
import numpy as np

from backend.config import APPLIANCE_METADATA, RuntimeSettings
from backend.prediction.confidence import evaluate_confidence_gating
from backend.prediction.dynamic_stopping import run_dynamic_stopping
from backend.preprocessing.epoching import EpochedBlock
from backend.safety.risk_engine import assess_appliance_risk
from backend.safety.safety_validator import validate_command_safety


def evaluate_experiment_b_c_d(
    appliance: str,
    model_name: str,
    blocks: List[EpochedBlock],
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    calibration_temp: float,
    q_hat: float,
    settings: RuntimeSettings,
) -> Dict[str, Any]:
    """
    Evaluate Experiment B (Confidence Gating), Experiment C (Dynamic Stopping),
    and Experiment D (Complete NeuroHome Risk+Safety+Agent) on real test blocks.
    """
    meta = APPLIANCE_METADATA[appliance]
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {"total_blocks": 0}

    # Experiment B: Full-trial Confidence Gating
    b_accepted = 0
    b_rejected = 0
    b_correct_accepted = 0
    b_false_accepted = 0

    # Experiment C: Dynamic Stopping
    c_trials: List[int] = []
    c_stabilities: List[float] = []
    c_correct = 0
    c_times_ms: List[float] = []

    # Experiment D: Complete NeuroHome (Risk + Safety)
    d_executed = 0
    d_need_confirm = 0
    d_rejected = 0
    d_false_actuations = 0

    for blk in blocks:
        true_stim = blk.target_stimulus
        t0 = time.perf_counter()
        ds_res = run_dynamic_stopping(
            block=blk,
            predict_logits_fn=predict_logits_fn,
            calibration_temp=calibration_temp,
            settings=settings,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        c_times_ms.append(dt_ms)
        c_trials.append(ds_res.trials_used)
        c_stabilities.append(ds_res.stability_score)
        if true_stim is not None and ds_res.predicted_stimulus == true_stim:
            c_correct += 1

        conf_res = evaluate_confidence_gating(
            calibrated_probs=ds_res.final_probabilities,
            stability_score=ds_res.stability_score,
            settings=settings,
            q_hat=q_hat,
            trials_exhausted=(ds_res.trials_used >= ds_res.max_trials_available),
        )
        if conf_res.accepted_for_risk_check:
            b_accepted += 1
            if true_stim is not None:
                if conf_res.predicted_stimulus == true_stim:
                    b_correct_accepted += 1
                else:
                    b_false_accepted += 1
        else:
            b_rejected += 1

        cmd_code = meta["commands"][conf_res.predicted_stimulus]["code"]
        risk = assess_appliance_risk(
            appliance=appliance,
            command_code=cmd_code,
            confidence=conf_res.confidence,
            stability_score=ds_res.stability_score,
            current_state=meta["default_state"],
            command_history=[],
            settings=settings,
        )
        safety = validate_command_safety(
            risk=risk,
            confidence=conf_res.confidence,
            confidence_category=conf_res.category,
            stability_score=ds_res.stability_score,
            trials_used=ds_res.trials_used,
            max_trials_available=ds_res.max_trials_available,
            settings=settings,
            user_confirmed=False,
            log_decision=False,
        )
        if safety.decision == "EXECUTE":
            d_executed += 1
            if true_stim is not None and conf_res.predicted_stimulus != true_stim:
                d_false_actuations += 1
        elif safety.decision == "NEED_CONFIRMATION":
            d_need_confirm += 1
        else:
            d_rejected += 1

    return {
        "total_blocks": n_blocks,
        "experiment_b_confidence_gating": {
            "accepted_predictions": b_accepted,
            "rejected_predictions": b_rejected,
            "acceptance_rate": round(b_accepted / n_blocks, 4),
            "rejection_rate": round(b_rejected / n_blocks, 4),
            "false_command_acceptance_count": b_false_accepted,
            "false_command_acceptance_rate": round(b_false_accepted / n_blocks, 4),
            "accepted_accuracy": round(b_correct_accepted / max(1, b_accepted), 4),
        },
        "experiment_c_dynamic_stopping": {
            "average_trials": round(float(np.mean(c_trials)), 3),
            "decision_time_ms": round(float(np.mean(c_times_ms)), 3),
            "average_stability": round(float(np.mean(c_stabilities)), 4),
            "classification_accuracy": round(c_correct / n_blocks, 4),
        },
        "experiment_d_complete_neurohome": {
            "auto_executed": d_executed,
            "needs_confirmation": d_need_confirm,
            "rejected_or_gated": d_rejected,
            "false_actuation_count": d_false_actuations,
            "false_actuation_rate": round(d_false_actuations / n_blocks, 4),
        },
    }
