"""Runners for Experiments A (Baseline), B (Confidence Gating), C (Dynamic Stopping), D (Complete NeuroHome)."""
from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, List, Optional

from backend.config import RuntimeSettings
from backend.database.database import append_csv_row, insert_row, query_rows, utc_now_iso
from backend.experiments.experiment_metrics import evaluate_experiment_b_c_d
from backend.models.model_factory import MODEL_REGISTRY
from backend.preprocessing.pipeline import prepare_appliance_dataset
from backend.training.model_manager import load_trained_predictor
from backend.training.trainer import train_and_evaluate_model


def run_experiments(
    appliance: str,
    settings: RuntimeSettings,
    models_to_run: Optional[List[str]] = None,
    epochs: int = 16,
    debug_mode: bool = False,
    split_mode: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    model_names = models_to_run or list(MODEL_REGISTRY.keys())
    exp_id = f"exp_{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()

    if progress_cb:
        progress_cb(0.05, f"Preparing {appliance} dataset (split={split_mode}, debug={debug_mode})")

    prep = prepare_appliance_dataset(
        appliance=appliance,
        settings=settings,
        split_mode=split_mode,
        max_subjects=4 if debug_mode else None,
        max_files_per_subject=10 if debug_mode else None,
        progress_cb=(lambda p, msg: progress_cb(0.05 + 0.25 * p, msg)) if progress_cb else None,
    )

    model_results: List[Dict[str, Any]] = []
    total_m = len(model_names)

    for idx, m_name in enumerate(model_names):
        base_p = 0.30 + (idx / max(1, total_m)) * 0.65
        span_p = 0.65 / max(1, total_m)
        train_res = train_and_evaluate_model(
            appliance=appliance,
            model_name=m_name,
            settings=settings,
            epochs=epochs,
            debug_mode=debug_mode,
            split_mode=split_mode,
            prepared_data=prep,
            progress_cb=(lambda p, msg, bp=base_p, sp=span_p: progress_cb(bp + sp * 0.8 * p, msg)) if progress_cb else None,
        )

        predict_fn, model_meta, _ = load_trained_predictor(appliance, m_name)
        bcd = evaluate_experiment_b_c_d(
            appliance=appliance,
            model_name=m_name,
            blocks=prep.test_blocks,
            predict_logits_fn=predict_fn,
            calibration_temp=float(model_meta.get("calibration_temp", 1.0)),
            q_hat=float(model_meta.get("conformal_q_hat", 0.90)),
            settings=settings,
        )

        combined = {
            "experiment_id": exp_id,
            "appliance": appliance,
            "model_name": m_name,
            "display_name": MODEL_REGISTRY[m_name]["display_name"],
            "runtime_engine": train_res["runtime_engine"],
            "debug_mode": debug_mode,
            "split_strategy": prep.split_strategy,
            "experiment_a_baseline": train_res["command_metrics"],
            "epoch_metrics": train_res["epoch_metrics"],
            "training_time_sec": train_res["training_time_sec"],
            "block_inference_ms": train_res["block_inference_ms"],
            **bcd,
        }
        model_results.append(combined)

        # Persist to SQLite and experiment_results.csv
        for exp_label, payload in [
            ("Experiment_A_Baseline", combined["experiment_a_baseline"]),
            ("Experiment_B_Confidence_Gating", bcd["experiment_b_confidence_gating"]),
            ("Experiment_C_Dynamic_Stopping", bcd["experiment_c_dynamic_stopping"]),
            ("Experiment_D_Complete_NeuroHome", bcd["experiment_d_complete_neurohome"]),
        ]:
            insert_row(
                "experiment_results",
                {
                    "created_at": now,
                    "experiment_id": exp_id,
                    "experiment_name": exp_label,
                    "appliance": appliance,
                    "model_name": m_name,
                    "debug_mode": int(debug_mode),
                    "metrics_json": json.dumps(payload),
                },
            )

        append_csv_row(
            "experiment_results.csv",
            [
                "timestamp", "experiment_id", "appliance", "model_name", "runtime_engine", "debug_mode",
                "split_strategy", "cmd_accuracy", "cmd_f1", "accepted_rate", "rejected_rate",
                "false_cmd_acceptance_rate", "avg_trials", "decision_time_ms", "avg_stability",
                "auto_executed", "needs_confirmation", "false_actuation_rate",
            ],
            {
                "timestamp": now,
                "experiment_id": exp_id,
                "appliance": appliance,
                "model_name": m_name,
                "runtime_engine": train_res["runtime_engine"],
                "debug_mode": debug_mode,
                "split_strategy": prep.split_strategy,
                "cmd_accuracy": combined["experiment_a_baseline"]["accuracy"],
                "cmd_f1": combined["experiment_a_baseline"]["f1_score"],
                "accepted_rate": bcd["experiment_b_confidence_gating"]["acceptance_rate"],
                "rejected_rate": bcd["experiment_b_confidence_gating"]["rejection_rate"],
                "false_cmd_acceptance_rate": bcd["experiment_b_confidence_gating"]["false_command_acceptance_rate"],
                "avg_trials": bcd["experiment_c_dynamic_stopping"]["average_trials"],
                "decision_time_ms": bcd["experiment_c_dynamic_stopping"]["decision_time_ms"],
                "avg_stability": bcd["experiment_c_dynamic_stopping"]["average_stability"],
                "auto_executed": bcd["experiment_d_complete_neurohome"]["auto_executed"],
                "needs_confirmation": bcd["experiment_d_complete_neurohome"]["needs_confirmation"],
                "false_actuation_rate": bcd["experiment_d_complete_neurohome"]["false_actuation_rate"],
            },
        )

    if progress_cb:
        progress_cb(1.0, f"Completed Experiments A-D for {appliance}")

    return {
        "experiment_id": exp_id,
        "created_at": now,
        "appliance": appliance,
        "debug_mode": debug_mode,
        "split_strategy": prep.split_strategy,
        "test_blocks_count": len(prep.test_blocks),
        "results": model_results,
    }


def list_experiment_results(limit: int = 50) -> List[Dict[str, Any]]:
    rows = query_rows("SELECT * FROM experiment_results ORDER BY id DESC LIMIT ?", (limit,))
    for r in rows:
        r["metrics"] = json.loads(r["metrics_json"])
        del r["metrics_json"]
    return rows
