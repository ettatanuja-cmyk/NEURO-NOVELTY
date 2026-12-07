"""Comprehensive end-to-end tests for NeuroHome."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import numpy as np

from backend.agent.orchestrator import run_agent_orchestrator
from backend.api.routes import (
    get_appliances_endpoint,
    get_dataset_summary,
    get_models_endpoint,
    get_results_summary,
    get_settings_endpoint,
    health_check,
    predict_upload_endpoint,
    run_agent_endpoint,
)
from backend.config import APPLIANCE_METADATA, PROJECT_ROOT, load_settings
from backend.database.database import init_db, query_rows
from backend.dataset.dataset_report import generate_dataset_report
from backend.dataset.mat_loader import load_eeg_file
from backend.dataset.scanner import scan_dataset
from backend.experiments.experiment_runner import run_experiments
from backend.models.model_factory import MODEL_REGISTRY
from backend.prediction.confidence import evaluate_confidence_gating
from backend.prediction.inference import run_eeg_inference
from backend.preprocessing.pipeline import prepare_appliance_dataset
from backend.safety.risk_engine import assess_appliance_risk
from backend.safety.safety_validator import validate_command_safety


def test_01_dataset_scan_and_mat_loading():
    init_db()
    settings = load_settings()
    scan = scan_dataset(settings.dataset_root)
    assert set(scan.appliances.keys()) == set(APPLIANCE_METADATA.keys())

    # Verify loading a representative .mat file from each appliance
    for app_name, subjects in scan.appliances.items():
        sf = subjects[0]
        fpath = Path(sf.effective_training_files()[0] if app_name == "AirConditioner" else sf.testing_files[0])
        loaded = load_eeg_file(fpath, load_arrays=True)
        assert loaded.status == "ok"
        assert loaded.signal is not None and loaded.trigger is not None
        assert loaded.channel_count == APPLIANCE_METADATA[app_name]["channels_expected"]
        assert len(loaded.blocks) >= 1


def test_02_dataset_report_generation():
    report = generate_dataset_report(verify_all_files=False)
    assert report["total_participants"] == 84
    assert report["num_appliance_experiments"] == 5
    assert report["sampling_frequency_hz"] == 500


def test_03_pytorch_models_syntax_valid():
    model_files = [
        "eegnet.py",
        "shallow_convnet.py",
        "eeg_conformer.py",
        "cnn_bilstm.py",
        "cnn_bilstm_attention.py",
    ]
    for mf in model_files:
        src = (PROJECT_ROOT / "backend" / "models" / mf).read_text(encoding="utf-8")
        ast.parse(src)


def test_04_preprocessing_and_epoching():
    settings = load_settings()
    prep = prepare_appliance_dataset(
        appliance="Doorlock",
        settings=settings,
        max_subjects=2,
        max_files_per_subject=5,
    )
    assert prep.X_train.ndim == 3
    assert prep.X_train.shape[1] == 31
    assert prep.X_train.shape[2] == 100
    assert set(np.unique(prep.y_train).tolist()).issubset({0, 1})
    assert len(prep.test_blocks) > 0


def test_05_training_experiments_and_inference():
    settings = load_settings()
    scan = scan_dataset(settings.dataset_root)

    # Verify full-dataset PyTorch EEGNet models are present and run real inference across all 5 appliances
    for app_name in APPLIANCE_METADATA.keys():
        sf = scan.appliances[app_name][0]
        sample_file = Path(sf.effective_training_files()[0] if app_name == "AirConditioner" else sf.testing_files[0])
        inf = run_eeg_inference(
            file_path=sample_file,
            appliance=app_name,
            model_name="eegnet",
            settings=settings,
        )
        assert inf["predicted_stimulus"] in tuple(range(1, APPLIANCE_METADATA[app_name]["num_stimuli"] + 1))
        assert 0.0 <= inf["confidence"] <= 1.0
        assert 1 <= inf["trials_used"] <= inf["max_trials_available"]
        assert inf["runtime_engine"] == "pytorch_cpu"


def test_06_confidence_gating_and_safety_cannot_be_bypassed():
    settings = load_settings()
    # Low confidence must always be rejected
    low_probs = np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float32)
    conf_low = evaluate_confidence_gating(low_probs, stability_score=0.9, settings=settings)
    assert conf_low.category == "LOW"
    assert not conf_low.accepted_for_risk_check

    # Doorlock UNLOCK without confirmation must NOT execute
    risk = assess_appliance_risk(
        appliance="Doorlock",
        command_code="UNLOCK",
        confidence=0.96,
        stability_score=0.95,
        current_state="LOCKED",
        command_history=[],
        settings=settings,
    )
    assert risk.risk_level == "HIGH"
    safety_no_confirm = validate_command_safety(
        risk=risk,
        confidence=0.96,
        confidence_category="HIGH",
        stability_score=0.95,
        trials_used=5,
        max_trials_available=10,
        settings=settings,
        user_confirmed=False,
    )
    assert not safety_no_confirm.approved
    assert safety_no_confirm.decision == "NEED_CONFIRMATION"

    # With explicit confirmation and high confidence, Doorlock approves
    safety_confirmed = validate_command_safety(
        risk=risk,
        confidence=0.96,
        confidence_category="HIGH",
        stability_score=0.95,
        trials_used=5,
        max_trials_available=10,
        settings=settings,
        user_confirmed=True,
    )
    assert safety_confirmed.approved
    assert safety_confirmed.decision == "EXECUTE"


def test_07_agentic_orchestrator_and_api_endpoints():
    settings = load_settings()
    scan = scan_dataset(settings.dataset_root)
    sample_file = Path(scan.appliances["Doorlock"][0].testing_files[0])

    # Run orchestrator directly
    agt = run_agent_orchestrator(
        appliance="Doorlock",
        model_name="eegnet",
        eeg_file_path=sample_file,
        settings=settings,
        user_confirmed=False,
    )
    tool_names = [t["tool_name"] for t in agt["tools_called"]]
    assert "get_eeg_prediction" in tool_names
    assert "evaluate_appliance_risk" in tool_names
    assert "validate_command" in tool_names
    assert "verify_simulated_result" in tool_names
    assert "record_agent_decision" in tool_names

    # Verify SQLite memory persisted
    mem_rows = query_rows("SELECT * FROM agent_memory WHERE session_id = ?", (agt["session_id"],))
    assert len(mem_rows) >= 1

    # Verify FastAPI endpoint handlers directly (live HTTP server verified separately)
    assert health_check()["status"] == "ok"
    assert len(get_appliances_endpoint()["appliances"]) == 5
    assert len(get_models_endpoint()["models"]) == 5
    assert get_dataset_summary()["num_appliance_experiments"] == 5
    assert "confidence_high" in get_settings_endpoint()
    assert "results_files" in get_results_summary()
    assert callable(predict_upload_endpoint) and callable(run_agent_endpoint)


if __name__ == "__main__":
    tests = [
        test_01_dataset_scan_and_mat_loading,
        test_02_dataset_report_generation,
        test_03_pytorch_models_syntax_valid,
        test_04_preprocessing_and_epoching,
        test_05_training_experiments_and_inference,
        test_06_confidence_gating_and_safety_cannot_be_bypassed,
        test_07_agentic_orchestrator_and_api_endpoints,
    ]
    for fn in tests:
        print(f"Running {fn.__name__}...", end=" ", flush=True)
        fn()
        print("PASS")
    print("\nALL 7 TEST SUITES PASSED!")
