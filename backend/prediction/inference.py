"""End-to-end EEG inference combining preprocessing, model scoring, dynamic stopping, and confidence gating."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import APPLIANCE_METADATA, RuntimeSettings
from backend.database.database import append_csv_row, insert_row, utc_now_iso
from backend.prediction.confidence import evaluate_confidence_gating
from backend.prediction.dynamic_stopping import run_dynamic_stopping
from backend.preprocessing.pipeline import preprocess_single_file
from backend.training.model_manager import load_trained_predictor


def run_eeg_inference(
    file_path: Path,
    appliance: str,
    model_name: str,
    settings: RuntimeSettings,
    block_index: int = 0,
    input_mode: str = "offline_eeg_replay",
    max_trials: Optional[int] = None,
    min_trials: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run full offline EEG replay inference on a .mat file.
    Clearly marks input_mode='offline_eeg_replay' (never claims live headset input).
    """
    if appliance not in APPLIANCE_METADATA:
        raise ValueError(f"Unknown appliance: {appliance}")
    meta_app = APPLIANCE_METADATA[appliance]

    t0 = time.perf_counter()
    predict_logits_fn, model_meta, standardizer = load_trained_predictor(appliance, model_name)

    blocks, prep_info = preprocess_single_file(
        file_path=file_path,
        appliance=appliance,
        settings=settings,
        subject_id="replay",
        expected_channels=model_meta["channels"],
    )
    if not blocks:
        raise ValueError(f"No valid EEG stimulus blocks extracted from {file_path.name}")
    if block_index < 0 or block_index >= len(blocks):
        block_index = 0

    blk = blocks[block_index]
    blk.epochs = standardizer.transform(blk.epochs)

    ds_res = run_dynamic_stopping(
        block=blk,
        predict_logits_fn=predict_logits_fn,
        calibration_temp=float(model_meta.get("calibration_temp", 1.0)),
        settings=settings,
        requested_max_trials=max_trials,
        requested_min_trials=min_trials,
    )
    conf_res = evaluate_confidence_gating(
        calibrated_probs=ds_res.final_probabilities,
        stability_score=ds_res.stability_score,
        settings=settings,
        q_hat=float(model_meta.get("conformal_q_hat", 0.90)),
        trials_exhausted=(ds_res.trials_used >= (max_trials or settings.max_trials)),
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    cmd_map = meta_app["commands"]
    pred_cmd_info = cmd_map[conf_res.predicted_stimulus]
    true_stim = blk.target_stimulus
    true_cmd_info = cmd_map.get(true_stim) if true_stim is not None else None

    prob_dict = {
        cmd_map[i + 1]["code"]: round(float(ds_res.final_probabilities[i]), 4)
        for i in range(len(ds_res.final_probabilities))
    }
    conformal_cmds = [cmd_map[s]["code"] for s in conf_res.conformal_set if s in cmd_map]

    now = utc_now_iso()
    pred_id = insert_row(
        "predictions",
        {
            "created_at": now,
            "appliance": appliance,
            "model_name": model_name,
            "source_file": file_path.name,
            "input_mode": input_mode,
            "predicted_stimulus": conf_res.predicted_stimulus,
            "predicted_command": pred_cmd_info["code"],
            "true_stimulus": true_stim,
            "true_command": true_cmd_info["code"] if true_cmd_info else None,
            "confidence": conf_res.confidence,
            "confidence_category": conf_res.category,
            "entropy": conf_res.entropy,
            "conformal_set_json": json.dumps(conformal_cmds),
            "trials_used": ds_res.trials_used,
            "stability_score": ds_res.stability_score,
            "latency_ms": latency_ms,
            "probabilities_json": json.dumps(prob_dict),
        },
    )

    insert_row(
        "confidence_logs",
        {
            "created_at": now,
            "prediction_id": pred_id,
            "appliance": appliance,
            "confidence": conf_res.confidence,
            "category": conf_res.category,
            "accepted": int(conf_res.accepted_for_risk_check),
            "action_status": conf_res.action_status,
            "reason": conf_res.reason,
        },
    )

    insert_row(
        "dynamic_stopping_logs",
        {
            "created_at": now,
            "prediction_id": pred_id,
            "appliance": appliance,
            "trials_used": ds_res.trials_used,
            "max_trials": ds_res.max_trials_available,
            "stopped_early": int(ds_res.stopped_early),
            "stability_score": ds_res.stability_score,
            "predicted_stimulus": ds_res.predicted_stimulus,
            "decision": ds_res.decision,
            "reason": ds_res.reason,
            "progression_json": json.dumps(ds_res.progression),
        },
    )

    append_csv_row(
        "predictions.csv",
        [
            "timestamp", "prediction_id", "appliance", "model_name", "source_file", "input_mode",
            "predicted_stimulus", "predicted_command", "true_stimulus", "true_command",
            "confidence", "confidence_category", "entropy", "trials_used", "stability_score", "latency_ms",
        ],
        {
            "timestamp": now,
            "prediction_id": pred_id,
            "appliance": appliance,
            "model_name": model_name,
            "source_file": file_path.name,
            "input_mode": input_mode,
            "predicted_stimulus": conf_res.predicted_stimulus,
            "predicted_command": pred_cmd_info["code"],
            "true_stimulus": true_stim if true_stim is not None else "",
            "true_command": true_cmd_info["code"] if true_cmd_info else "",
            "confidence": conf_res.confidence,
            "confidence_category": conf_res.category,
            "entropy": conf_res.entropy,
            "trials_used": ds_res.trials_used,
            "stability_score": ds_res.stability_score,
            "latency_ms": latency_ms,
        },
    )

    append_csv_row(
        "confidence_log.csv",
        ["timestamp", "prediction_id", "appliance", "confidence", "category", "accepted", "action_status", "reason"],
        {
            "timestamp": now,
            "prediction_id": pred_id,
            "appliance": appliance,
            "confidence": conf_res.confidence,
            "category": conf_res.category,
            "accepted": conf_res.accepted_for_risk_check,
            "action_status": conf_res.action_status,
            "reason": conf_res.reason,
        },
    )

    append_csv_row(
        "dynamic_stopping.csv",
        ["timestamp", "prediction_id", "appliance", "trials_used", "max_trials", "stopped_early", "stability_score", "decision", "reason"],
        {
            "timestamp": now,
            "prediction_id": pred_id,
            "appliance": appliance,
            "trials_used": ds_res.trials_used,
            "max_trials": ds_res.max_trials_available,
            "stopped_early": ds_res.stopped_early,
            "stability_score": ds_res.stability_score,
            "decision": ds_res.decision,
            "reason": ds_res.reason,
        },
    )

    return {
        "prediction_id": pred_id,
        "appliance": appliance,
        "model_name": model_name,
        "runtime_engine": model_meta.get("runtime_engine"),
        "source_file": file_path.name,
        "block_index": block_index,
        "total_blocks_in_file": len(blocks),
        "input_mode": input_mode,
        "predicted_stimulus": conf_res.predicted_stimulus,
        "predicted_command": pred_cmd_info["code"],
        "predicted_label": pred_cmd_info["label"],
        "target_state": pred_cmd_info["target_state"],
        "true_stimulus": true_stim,
        "true_command": true_cmd_info["code"] if true_cmd_info else None,
        "true_label": true_cmd_info["label"] if true_cmd_info else None,
        "confidence": conf_res.confidence,
        "confidence_category": conf_res.category,
        "prediction_status": conf_res.action_status,
        "confidence_reason": conf_res.reason,
        "entropy": conf_res.entropy,
        "conformal_set": conformal_cmds,
        "trials_used": ds_res.trials_used,
        "max_trials_available": ds_res.max_trials_available,
        "stopped_early": ds_res.stopped_early,
        "stability_score": ds_res.stability_score,
        "stopping_decision": ds_res.decision,
        "stopping_reason": ds_res.reason,
        "trial_progression": ds_res.progression,
        "latency_ms": latency_ms,
        "probabilities": prob_dict,
        "preprocessing_info": prep_info,
    }
