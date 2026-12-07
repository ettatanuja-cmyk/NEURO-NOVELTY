"""Model manager for loading trained weights, preprocessing configs, and metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from backend.config import APPLIANCE_METADATA, MODELS_DIR
from backend.database.database import query_rows
from backend.models.model_factory import MODEL_REGISTRY, build_pytorch_model
from backend.models.numpy_neural_fallback import NumpyEEGClassifier
from backend.models.torch_runtime import TORCH_AVAILABLE, get_runtime_status, torch
from backend.preprocessing.normalization import ChannelStandardizer


def artifact_prefix(appliance: str, model_name: str) -> Path:
    return MODELS_DIR / f"{appliance}_{model_name}"


def list_trained_models() -> List[Dict[str, Any]]:
    """Return status and latest metrics for all (appliance, model) combinations."""
    latest_metrics = query_rows(
        """
        SELECT m.*
        FROM model_metrics m
        INNER JOIN (
            SELECT appliance, model_name, MAX(id) AS max_id
            FROM model_metrics
            GROUP BY appliance, model_name
        ) latest ON m.id = latest.max_id
        ORDER BY m.appliance, m.model_name
        """
    )
    metric_map = {(r["appliance"], r["model_name"]): r for r in latest_metrics}

    out: List[Dict[str, Any]] = []
    for model_key, minfo in MODEL_REGISTRY.items():
        app_statuses: Dict[str, Any] = {}
        for app_key in APPLIANCE_METADATA.keys():
            meta_file = MODELS_DIR / f"{app_key}_{model_key}_meta.json"
            m_row = metric_map.get((app_key, model_key))
            trained = meta_file.exists()
            meta_data = json.loads(meta_file.read_text(encoding="utf-8")) if trained else {}
            app_statuses[app_key] = {
                "trained": trained,
                "runtime_engine": meta_data.get("runtime_engine"),
                "debug_mode": meta_data.get("debug_mode"),
                "metrics": {
                    "command_accuracy": m_row["command_accuracy"] if m_row else None,
                    "command_precision": m_row["command_precision"] if m_row else None,
                    "command_recall": m_row["command_recall"] if m_row else None,
                    "command_f1": m_row["command_f1"] if m_row else None,
                    "epoch_accuracy": m_row["epoch_accuracy"] if m_row else None,
                    "epoch_f1": m_row["epoch_f1"] if m_row else None,
                    "confusion_matrix": json.loads(m_row["confusion_matrix_json"]) if (m_row and m_row.get("confusion_matrix_json")) else None,
                    "training_time_sec": m_row["training_time_sec"] if m_row else None,
                    "inference_time_ms": m_row["inference_time_ms"] if m_row else None,
                } if m_row else None,
            }
        out.append({
            "model_name": model_key,
            "display_name": minfo["display_name"],
            "architecture": minfo["architecture"],
            "description": minfo["description"],
            "has_attention": minfo["has_attention"],
            "appliances": app_statuses,
        })
    return out


def load_trained_predictor(
    appliance: str,
    model_name: str,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict[str, Any], ChannelStandardizer]:
    """
    Load a trained model + metadata + channel standardizer for inference.
    Returns (predict_logits_fn, model_meta, standardizer).
    """
    meta_path = MODELS_DIR / f"{appliance}_{model_name}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No trained model found for {appliance}/{model_name}. Train the model first.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    prep_path = MODELS_DIR / f"{appliance}_preprocessing.json"
    if not prep_path.exists():
        raise FileNotFoundError(f"Missing preprocessing config: {prep_path}")
    prep_cfg = json.loads(prep_path.read_text(encoding="utf-8"))
    standardizer = ChannelStandardizer.from_dict(prep_cfg["standardizer"])

    weights_path = Path(meta["weights_path"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing model weights file: {weights_path}")

    engine = meta.get("runtime_engine", "numpy_fallback")
    if engine.startswith("pytorch"):
        if not TORCH_AVAILABLE:
            rt = get_runtime_status()
            raise RuntimeError(
                f"Model {appliance}/{model_name} was saved as PyTorch weights, but PyTorch is blocked in this runtime: {rt['torch_error']}"
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = build_pytorch_model(
            model_name=model_name,
            n_channels=meta["channels"],
            n_samples=meta["epoch_samples"],
            n_classes=2,
        )
        state = torch.load(str(weights_path), map_location=device)
        net.load_state_dict(state)
        net.to(device)
        net.eval()

        def _predict_pt(X: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xt = torch.tensor(X, dtype=torch.float32, device=device)
                return net(xt).cpu().numpy()

        return _predict_pt, meta, standardizer

    # NumPy neural fallback weights
    clf = NumpyEEGClassifier.load(weights_path)
    return clf.predict_logits, meta, standardizer
