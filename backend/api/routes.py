"""FastAPI routes for NeuroHome."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

from backend.agent.orchestrator import get_agent_history, get_latest_agent_status, run_agent_orchestrator
from backend.config import (
    APPLIANCE_METADATA,
    DATABASE_DIR,
    RESULTS_DIR,
    RuntimeSettings,
    load_settings,
    save_settings,
)
from backend.database.database import query_rows
from backend.dataset.dataset_report import generate_dataset_report, get_cached_dataset_report
from backend.dataset.scanner import scan_dataset
from backend.experiments.experiment_runner import list_experiment_results, run_experiments
from backend.models.model_factory import MODEL_REGISTRY
from backend.models.torch_runtime import get_runtime_status
from backend.prediction.inference import run_eeg_inference
from backend.preprocessing.pipeline import prepare_appliance_dataset
from backend.safety.risk_engine import assess_appliance_risk
from backend.safety.safety_validator import validate_command_safety
from backend.simulator.appliance_controller import execute_simulated_appliance_command
from backend.simulator.appliance_state import get_all_appliance_states, get_appliance_state, get_command_history
from backend.training.model_manager import list_trained_models
from backend.training.trainer import train_and_evaluate_model

logger = logging.getLogger("neurohome.api")
router = APIRouter(prefix="/api")

UPLOAD_DIR = DATABASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# In-memory background job registry for training, preprocessing, and experiments
_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def _create_job(kind: str, description: str) -> str:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "description": description,
            "status": "running",
            "progress": 0.0,
            "message": "Queued",
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(job_id: str, progress: float, message: str, status: str = "running", result: Any = None, error: Optional[str] = None) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update({
                "progress": round(float(progress), 4),
                "message": message,
                "status": status,
                "result": result,
                "error": error,
            })


# --- Pydantic Schemas ---

class ScanRequest(BaseModel):
    dataset_root: Optional[str] = None
    verify_all_files: bool = True


class PreprocessRequest(BaseModel):
    appliance: str
    split_mode: str = "auto"
    debug_mode: bool = False


class TrainRequest(BaseModel):
    appliance: str
    model_name: Optional[str] = None  # None -> train all 5 models sequentially
    epochs: int = Field(default=10, ge=1, le=200)
    batch_size: int = Field(default=256, ge=8, le=1024)
    learning_rate: float = Field(default=2e-3, gt=0.0, le=0.5)
    seed: int = 42
    debug_mode: bool = False
    split_mode: str = "auto"
    run_in_background: bool = True


class PredictSampleRequest(BaseModel):
    appliance: str
    model_name: str = "eegnet"
    sample_file_path: str
    block_index: int = 0
    max_trials: Optional[int] = None


class AgentRunRequest(BaseModel):
    appliance: str
    model_name: str = "eegnet"
    sample_file_path: str
    block_index: int = 0
    user_confirmed: bool = False
    max_trials: Optional[int] = None


class ManualSimulatorCommandRequest(BaseModel):
    appliance: str
    command_code: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    stability_score: float = Field(default=1.0, ge=0.0, le=1.0)
    user_confirmed: bool = False


class ExperimentRunRequest(BaseModel):
    appliance: str
    models: Optional[List[str]] = None
    epochs: int = Field(default=8, ge=1, le=100)
    debug_mode: bool = True
    split_mode: str = "auto"
    run_in_background: bool = True


class SettingsUpdateRequest(BaseModel):
    bandpass_low_hz: Optional[float] = None
    bandpass_high_hz: Optional[float] = None
    apply_notch: Optional[bool] = None
    notch_freq_hz: Optional[float] = None
    confidence_high: Optional[float] = None
    confidence_medium: Optional[float] = None
    min_trials: Optional[int] = None
    max_trials: Optional[int] = None
    stability_window: Optional[int] = None
    selected_model: Optional[str] = None
    risk_levels: Optional[Dict[str, str]] = None
    high_risk_min_confidence: Optional[float] = None
    medium_risk_min_confidence: Optional[float] = None
    low_risk_min_confidence: Optional[float] = None
    require_confirmation_for_high_risk: Optional[bool] = None
    llm_provider: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_enabled: Optional[bool] = None


# --- Endpoints ---

@router.get("/health")
def health_check() -> Dict[str, Any]:
    rt = get_runtime_status()
    settings = load_settings()
    return {
        "status": "ok",
        "service": "NeuroHome Backend",
        "runtime": rt,
        "dataset_root": settings.dataset_root,
        "dataset_exists": Path(settings.dataset_root).exists(),
    }


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@router.get("/jobs")
def list_jobs() -> Dict[str, Any]:
    with _JOBS_LOCK:
        return {"jobs": list(_JOBS.values())[-20:]}


@router.get("/dataset/summary")
def get_dataset_summary() -> Dict[str, Any]:
    report = get_cached_dataset_report()
    if report is None:
        report = generate_dataset_report(verify_all_files=False)
    return report


@router.post("/dataset/scan")
def scan_dataset_endpoint(req: ScanRequest) -> Dict[str, Any]:
    try:
        return generate_dataset_report(dataset_root=req.dataset_root, verify_all_files=req.verify_all_files)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/dataset/samples")
def list_dataset_samples(appliance: Optional[str] = None, limit_per_appliance: int = 16) -> Dict[str, Any]:
    """Return valid dataset .mat sample file paths with verified target command info for offline replay."""
    from backend.dataset.mat_loader import load_eeg_file

    settings = load_settings()
    scan = scan_dataset(settings.dataset_root)
    samples: Dict[str, List[Dict[str, Any]]] = {}

    target_apps = [appliance] if appliance else list(scan.appliances.keys())
    for app in target_apps:
        if app not in scan.appliances:
            continue
        meta_cmds = APPLIANCE_METADATA[app]["commands"]
        real_samples: List[Dict[str, Any]] = []
        other_samples: List[Dict[str, Any]] = []

        for sf in scan.appliances[app]:
            candidates = sf.effective_training_files() if app == "AirConditioner" else (sf.testing_files or sf.effective_training_files())
            for fp in candidates[:5]:
                p = Path(fp)
                loaded = load_eeg_file(p, load_arrays=False)
                true_stim = loaded.blocks[0].target_stimulus if loaded.blocks else None
                cmd_info = meta_cmds.get(true_stim) if true_stim is not None else None
                item = {
                    "appliance": app,
                    "subject_id": sf.subject_id,
                    "filename": p.name,
                    "path": str(p),
                    "size_kb": str(round(p.stat().st_size / 1024.0, 1)),
                    "true_stimulus": true_stim,
                    "true_command": cmd_info["code"] if cmd_info else None,
                    "true_label": cmd_info["label"] if cmd_info else None,
                }
                if cmd_info and not cmd_info["code"].startswith("DUMMY_"):
                    real_samples.append(item)
                else:
                    other_samples.append(item)
                if len(real_samples) >= limit_per_appliance:
                    break
            if len(real_samples) >= limit_per_appliance:
                break

        combined = (real_samples + other_samples)[:limit_per_appliance]
        samples[app] = combined
    return {"samples": samples}


@router.post("/preprocessing/run")
def run_preprocessing_endpoint(req: PreprocessRequest) -> Dict[str, Any]:
    if req.appliance not in APPLIANCE_METADATA:
        raise HTTPException(status_code=400, detail=f"Unknown appliance: {req.appliance}")
    settings = load_settings()
    try:
        prep = prepare_appliance_dataset(
            appliance=req.appliance,
            settings=settings,
            split_mode=req.split_mode,
            max_subjects=4 if req.debug_mode else None,
            max_files_per_subject=10 if req.debug_mode else None,
        )
        return {
            "status": "completed",
            "appliance": prep.appliance,
            "split_strategy": prep.split_strategy,
            "channels": prep.channels,
            "epoch_samples": prep.epoch_samples,
            "train_epochs": int(prep.X_train.shape[0]),
            "val_epochs": int(prep.X_val.shape[0]),
            "test_epochs": int(prep.X_test.shape[0]),
            "test_blocks": len(prep.test_blocks),
            "train_subjects": prep.train_subjects,
            "val_subjects": prep.val_subjects,
            "test_subjects": prep.test_subjects,
            "skipped_files_count": len(prep.skipped_files),
            "preprocessing_config": {k: v for k, v in prep.preprocessing_config.items() if k != "standardizer"},
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/models")
def get_models_endpoint() -> Dict[str, Any]:
    return {
        "runtime": get_runtime_status(),
        "models": list_trained_models(),
    }


@router.post("/models/train")
def train_models_endpoint(req: TrainRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    if req.appliance not in APPLIANCE_METADATA:
        raise HTTPException(status_code=400, detail=f"Unknown appliance: {req.appliance}")
    if req.model_name and req.model_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model_name}")

    settings = load_settings()
    target_models = [req.model_name] if req.model_name else list(MODEL_REGISTRY.keys())

    if not req.run_in_background:
        results = []
        prep = prepare_appliance_dataset(
            appliance=req.appliance,
            settings=settings,
            split_mode=req.split_mode,
            max_subjects=4 if req.debug_mode else None,
            max_files_per_subject=10 if req.debug_mode else None,
        )
        for m in target_models:
            results.append(
                train_and_evaluate_model(
                    appliance=req.appliance,
                    model_name=m,
                    settings=settings,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    learning_rate=req.learning_rate,
                    seed=req.seed,
                    debug_mode=req.debug_mode,
                    split_mode=req.split_mode,
                    prepared_data=prep,
                )
            )
        return {"status": "completed", "results": results}

    job_id = _create_job("training", f"Train {', '.join(target_models)} on {req.appliance}")

    def _worker() -> None:
        try:
            _update_job(job_id, 0.05, f"Preparing {req.appliance} EEG epochs...")
            prep = prepare_appliance_dataset(
                appliance=req.appliance,
                settings=settings,
                split_mode=req.split_mode,
                max_subjects=4 if req.debug_mode else None,
                max_files_per_subject=10 if req.debug_mode else None,
                progress_cb=lambda p, msg: _update_job(job_id, 0.05 + 0.25 * p, msg),
            )
            results = []
            for idx, m in enumerate(target_models):
                bp = 0.30 + (idx / len(target_models)) * 0.68
                sp = 0.68 / len(target_models)
                res = train_and_evaluate_model(
                    appliance=req.appliance,
                    model_name=m,
                    settings=settings,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    learning_rate=req.learning_rate,
                    seed=req.seed,
                    debug_mode=req.debug_mode,
                    split_mode=req.split_mode,
                    prepared_data=prep,
                    progress_cb=lambda p, msg, _bp=bp, _sp=sp: _update_job(job_id, _bp + _sp * p, msg),
                )
                results.append(res)
            _update_job(job_id, 1.0, "Training completed", status="completed", result=results)
        except Exception as exc:
            logger.exception("Training job failed")
            _update_job(job_id, 1.0, f"Training failed: {exc}", status="failed", error=str(exc))

    background_tasks.add_task(_worker)
    return {"status": "accepted", "job_id": job_id}


@router.get("/models/metrics")
def get_model_metrics_endpoint(appliance: Optional[str] = None) -> Dict[str, Any]:
    if appliance:
        rows = query_rows("SELECT * FROM model_metrics WHERE appliance = ? ORDER BY id DESC LIMIT 50", (appliance,))
    else:
        rows = query_rows("SELECT * FROM model_metrics ORDER BY id DESC LIMIT 100")
    for r in rows:
        if r.get("confusion_matrix_json"):
            r["confusion_matrix"] = json.loads(r["confusion_matrix_json"])
            del r["confusion_matrix_json"]
    return {"metrics": rows}


async def _parse_eeg_request(request: Request) -> tuple[Dict[str, Any], Optional[tuple[str, bytes]]]:
    """Parse either application/json or multipart/form-data without requiring python-multipart."""
    ct_raw = request.headers.get("content-type") or ""
    ct = ct_raw.lower()
    if "application/json" in ct:
        body = await request.json()
        file_tuple = None
        if body.get("file_base64") and body.get("filename"):
            import base64
            raw_bytes = base64.b64decode(body["file_base64"])
            file_tuple = (body["filename"], raw_bytes)
        return body, file_tuple

    if "multipart/form-data" in ct:
        raw_body = await request.body()
        # Extract boundary preserving original case
        boundary = None
        for part in ct_raw.split(";"):
            part = part.strip()
            if part.lower().startswith("boundary="):
                boundary = part.split("=", 1)[1].strip().strip('"')
                break
        if not boundary:
            raise HTTPException(status_code=400, detail="Missing multipart boundary")

        fields: Dict[str, Any] = {}
        file_tuple: Optional[tuple[str, bytes]] = None
        sep = ("--" + boundary).encode("latin-1")
        chunks = raw_body.split(sep)
        for chunk in chunks[1:]:
            if chunk.startswith(b"--"):
                break
            if chunk.startswith(b"\r\n"):
                chunk = chunk[2:]
            if chunk.endswith(b"\r\n"):
                chunk = chunk[:-2]
            if b"\r\n\r\n" not in chunk:
                continue
            header_bytes, payload = chunk.split(b"\r\n\r\n", 1)
            headers_text = header_bytes.decode("utf-8", errors="replace")
            name = None
            filename = None
            for line in headers_text.split("\r\n"):
                if "content-disposition" in line.lower():
                    for seg in line.split(";"):
                        seg = seg.strip()
                        if seg.startswith("name="):
                            name = seg.split("=", 1)[1].strip('"')
                        elif seg.startswith("filename="):
                            filename = seg.split("=", 1)[1].strip('"')
            if filename is not None:
                file_tuple = (filename, payload)
            elif name is not None:
                val = payload.decode("utf-8", errors="replace")
                if val.lower() in ("true", "false"):
                    fields[name] = val.lower() == "true"
                else:
                    fields[name] = val
        return fields, file_tuple

    raise HTTPException(status_code=415, detail=f"Unsupported Content-Type: {ct}")


def _resolve_eeg_file(fields: Dict[str, Any], file_tuple: Optional[tuple[str, bytes]], selected_appliance: str) -> tuple[Path, str]:
    if file_tuple is not None:
        filename, payload = file_tuple
        if not filename or not filename.lower().endswith(".mat"):
            raise HTTPException(status_code=400, detail="Only .mat EEG files are supported.")
        dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{Path(filename).name}"
        dest.write_bytes(payload)
        return dest, "offline_eeg_upload"
    sample_file_path = fields.get("sample_file_path")
    if sample_file_path:
        target_path = Path(str(sample_file_path))
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample file not found: {sample_file_path}")
        # Prevent cross-appliance sample path mismatch
        known_folders = {"airconditioner", "bluetoothspeaker", "doorlock", "electriclight", "tv"}
        path_parts_lower = {p.lower() for p in target_path.parts}
        matched = known_folders & path_parts_lower
        if matched and selected_appliance.lower() not in matched:
            raise HTTPException(
                status_code=400,
                detail=f"Sample file belongs to {next(iter(matched))}, but selected appliance is {selected_appliance}.",
            )
        return target_path, "offline_eeg_replay"
    raise HTTPException(status_code=400, detail="Provide either an uploaded .mat file or sample_file_path.")


@router.post("/predict")
async def predict_upload_endpoint(request: Request) -> Dict[str, Any]:
    """Predict from either an uploaded .mat file OR a selected dataset sample path."""
    settings = load_settings()
    fields, file_tuple = await _parse_eeg_request(request)
    appliance = str(fields.get("appliance", ""))
    target_path, input_mode = _resolve_eeg_file(fields, file_tuple, appliance)

    model_name = str(fields.get("model_name") or settings.selected_model or "eegnet")
    block_index = int(fields.get("block_index") or 0)
    max_trials_raw = fields.get("max_trials")
    max_trials = int(max_trials_raw) if max_trials_raw not in (None, "", "null") else None

    try:
        return run_eeg_inference(
            file_path=target_path,
            appliance=appliance,
            model_name=model_name,
            settings=settings,
            block_index=block_index,
            input_mode=input_mode,
            max_trials=max_trials,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/agent/run")
async def run_agent_endpoint(request: Request) -> Dict[str, Any]:
    """Run full EEG prediction + Agentic AI orchestrator + Safety + Simulator."""
    settings = load_settings()
    fields, file_tuple = await _parse_eeg_request(request)
    appliance = str(fields.get("appliance", ""))
    target_path, _ = _resolve_eeg_file(fields, file_tuple, appliance)
    model_name = str(fields.get("model_name") or settings.selected_model or "eegnet")
    block_index = int(fields.get("block_index") or 0)
    uc_raw = fields.get("user_confirmed", False)
    user_confirmed = uc_raw if isinstance(uc_raw, bool) else str(uc_raw).lower() == "true"
    max_trials_raw = fields.get("max_trials")
    max_trials = int(max_trials_raw) if max_trials_raw not in (None, "", "null") else None

    try:
        res = run_agent_orchestrator(
            appliance=appliance,
            model_name=model_name,
            eeg_file_path=target_path,
            settings=settings,
            block_index=block_index,
            user_confirmed=user_confirmed,
            max_trials=max_trials,
        )
        res["appliances"] = get_all_appliance_states()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/agent/status")
def agent_status_endpoint() -> Dict[str, Any]:
    return get_latest_agent_status()


@router.get("/agent/history")
def agent_history_endpoint(limit: int = 20) -> Dict[str, Any]:
    return {"history": get_agent_history(limit=limit)}


@router.get("/appliances")
def get_appliances_endpoint() -> Dict[str, Any]:
    return {
        "appliances": get_all_appliance_states(),
        "command_history": get_command_history(limit=20),
    }


@router.post("/appliances/command")
def manual_appliance_command_endpoint(req: ManualSimulatorCommandRequest) -> Dict[str, Any]:
    """Execute a simulator command ONLY after passing the independent risk & safety validator."""
    settings = load_settings()
    try:
        state = get_appliance_state(req.appliance)
        hist = get_command_history(req.appliance, limit=10)
        risk = assess_appliance_risk(
            appliance=req.appliance,
            command_code=req.command_code,
            confidence=req.confidence,
            stability_score=req.stability_score,
            current_state=state["current_state"],
            command_history=hist,
            settings=settings,
        )
        conf_cat = "HIGH" if req.confidence >= settings.confidence_high else ("MEDIUM" if req.confidence >= settings.confidence_medium else "LOW")
        safety = validate_command_safety(
            risk=risk,
            confidence=req.confidence,
            confidence_category=conf_cat,
            stability_score=req.stability_score,
            trials_used=settings.max_trials,
            max_trials_available=settings.max_trials,
            settings=settings,
            user_confirmed=req.user_confirmed,
        )
        exec_res = execute_simulated_appliance_command(
            appliance=req.appliance,
            command_code=req.command_code,
            safety_result=safety,
            source="manual_confirmation" if req.user_confirmed else "api_command",
        )
        return {
            **exec_res,
            "appliances": get_all_appliance_states(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/experiments")
def get_experiments_endpoint(limit: int = 50) -> Dict[str, Any]:
    return {"experiments": list_experiment_results(limit=limit)}


@router.post("/experiments/run")
def run_experiments_endpoint(req: ExperimentRunRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    if req.appliance not in APPLIANCE_METADATA:
        raise HTTPException(status_code=400, detail=f"Unknown appliance: {req.appliance}")
    settings = load_settings()

    if not req.run_in_background:
        return run_experiments(
            appliance=req.appliance,
            settings=settings,
            models_to_run=req.models,
            epochs=req.epochs,
            debug_mode=req.debug_mode,
            split_mode=req.split_mode,
        )

    job_id = _create_job("experiment", f"Run Experiments A-D on {req.appliance}")

    def _worker() -> None:
        try:
            res = run_experiments(
                appliance=req.appliance,
                settings=settings,
                models_to_run=req.models,
                epochs=req.epochs,
                debug_mode=req.debug_mode,
                split_mode=req.split_mode,
                progress_cb=lambda p, msg: _update_job(job_id, p, msg),
            )
            _update_job(job_id, 1.0, "Experiments A-D completed", status="completed", result=res)
        except Exception as exc:
            logger.exception("Experiment job failed")
            _update_job(job_id, 1.0, f"Experiments failed: {exc}", status="failed", error=str(exc))

    background_tasks.add_task(_worker)
    return {"status": "accepted", "job_id": job_id}


@router.get("/results")
def get_results_summary() -> Dict[str, Any]:
    files = sorted([f.name for f in RESULTS_DIR.iterdir() if f.is_file()]) if RESULTS_DIR.exists() else []
    recent_preds = query_rows("SELECT * FROM predictions ORDER BY id DESC LIMIT 20")
    recent_risks = query_rows("SELECT * FROM risk_decisions ORDER BY id DESC LIMIT 20")
    return {
        "results_files": files,
        "recent_predictions": recent_preds,
        "recent_risk_decisions": recent_risks,
        "experiments": list_experiment_results(limit=40),
    }


@router.get("/settings")
def get_settings_endpoint() -> Dict[str, Any]:
    from dataclasses import asdict
    s = load_settings()
    data = asdict(s)
    # Never expose any API keys
    data["llm_api_key_configured"] = False
    return data


@router.put("/settings")
def update_settings_endpoint(req: SettingsUpdateRequest) -> Dict[str, Any]:
    from dataclasses import asdict
    s = load_settings()
    for k, v in req.model_dump(exclude_none=True).items():
        if hasattr(s, k):
            setattr(s, k, v)
    save_settings(s)
    return asdict(s)
