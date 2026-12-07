"""Model training pipeline supporting PyTorch (CPU/CUDA) and transparent NumPy fallback."""
from __future__ import annotations

import json
import random
import time
from typing import Any, Callable, Dict, Optional
import numpy as np

from backend.config import APPLIANCE_METADATA, MODELS_DIR, RuntimeSettings
from backend.database.database import append_csv_row, insert_row, utc_now_iso
from backend.models.model_factory import MODEL_REGISTRY, build_fallback_model, build_pytorch_model
from backend.models.torch_runtime import TORCH_AVAILABLE, get_runtime_status, nn, torch
from backend.preprocessing.pipeline import PreparedDataset, prepare_appliance_dataset
from backend.training.evaluator import evaluate_model


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _train_pytorch(
    model_name: str,
    prep: PreparedDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    progress_cb: Optional[Callable[[float, Dict[str, Any]], None]] = None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_pytorch_model(
        model_name=model_name,
        n_channels=prep.channels,
        n_samples=prep.epoch_samples,
        n_classes=2,
    ).to(device)

    counts = np.bincount(prep.y_train, minlength=2).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = torch.tensor(np.sum(counts) / (2.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    X_tr = torch.tensor(prep.X_train, dtype=torch.float32)
    y_tr = torch.tensor(prep.y_train, dtype=torch.long)
    X_va = torch.tensor(prep.X_val, dtype=torch.float32, device=device)
    y_va = torch.tensor(prep.y_val, dtype=torch.long, device=device)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    history = []
    no_improve = 0
    patience = 3

    n = X_tr.shape[0]
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            optimizer.zero_grad()
            logits = net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
            batches += 1

        scheduler.step()
        net.eval()
        with torch.no_grad():
            va_logits = net(X_va)
            va_loss = float(criterion(va_logits, y_va).item())
            va_acc = float((va_logits.argmax(dim=1) == y_va).float().mean().item())
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        row = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, batches), 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
        }
        history.append(row)
        if progress_cb:
            progress_cb(ep / max(1, epochs), row)
        if no_improve >= patience and ep >= 5:
            break

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()

    def _predict_fn(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            chunks = [net(torch.tensor(X[i:i + 1024], dtype=torch.float32, device=device)).cpu().numpy() for i in range(0, len(X), 1024)]
            return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float32)

    return net, best_state, _predict_fn, best_val_acc, history


def train_and_evaluate_model(
    appliance: str,
    model_name: str,
    settings: RuntimeSettings,
    epochs: int = 8,
    batch_size: int = 512,
    learning_rate: float = 2e-3,
    seed: int = 42,
    debug_mode: bool = False,
    split_mode: str = "auto",
    prepared_data: Optional[PreparedDataset] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Train a single model architecture on real EEG epochs for one appliance and save artifacts."""
    if appliance not in APPLIANCE_METADATA:
        raise ValueError(f"Unsupported appliance: {appliance}")
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model: {model_name}")

    _set_seeds(seed)

    if prepared_data is None:
        max_sub = 4 if debug_mode else None
        max_files = 10 if debug_mode else None
        prep = prepare_appliance_dataset(
            appliance=appliance,
            settings=settings,
            split_mode=split_mode,
            max_subjects=max_sub,
            max_files_per_subject=max_files,
            progress_cb=(lambda p, msg: progress_cb(0.35 * p, msg)) if progress_cb else None,
        )
    else:
        prep = prepared_data

    if debug_mode:
        epochs = min(epochs, 6)

    rt_status = get_runtime_status()
    t0 = time.perf_counter()

    if TORCH_AVAILABLE:
        _, best_state, predict_fn, best_val_acc, history = _train_pytorch(
            model_name=model_name,
            prep=prep,
            epochs=epochs,
            batch_size=batch_size,
            lr=learning_rate,
            seed=seed,
            progress_cb=(lambda p, row: progress_cb(0.35 + 0.55 * p, f"{model_name} epoch {row['epoch']}/{epochs}")) if progress_cb else None,
        )
        weights_path = MODELS_DIR / f"{appliance}_{model_name}.pt"
        torch.save(best_state, str(weights_path))
        runtime_engine = rt_status["runtime_engine"]
        notes = f"Trained with PyTorch on {rt_status['device']}"
    else:
        clf = build_fallback_model(
            model_name=model_name,
            n_channels=prep.channels,
            n_samples=prep.epoch_samples,
            n_classes=2,
            seed=seed,
        )
        res = clf.fit(
            prep.X_train,
            prep.y_train,
            prep.X_val,
            prep.y_val,
            epochs=epochs,
            batch_size=batch_size,
            lr=learning_rate,
            progress_cb=(lambda p, row: progress_cb(0.35 + 0.55 * p, f"{model_name} epoch {row['epoch']}/{epochs}")) if progress_cb else None,
        )
        best_val_acc = res["best_val_acc"]
        history = res["history"]
        predict_fn = clf.predict_logits
        weights_path = MODELS_DIR / f"{appliance}_{model_name}.npz"
        clf.save(weights_path)
        runtime_engine = "numpy_fallback"
        notes = f"NumPy neural fallback used because PyTorch DLL blocked: {rt_status['torch_error']}"

    train_time_sec = round(time.perf_counter() - t0, 3)

    if progress_cb:
        progress_cb(0.92, f"Evaluating {model_name} on held-out {appliance} test blocks")

    eval_out = evaluate_model(
        X_test=prep.X_test,
        y_test=prep.y_test,
        val_blocks=prep.val_blocks,
        test_blocks=prep.test_blocks,
        predict_logits_fn=predict_fn,
        num_stimuli=prep.num_stimuli,
    )

    now = utc_now_iso()
    cmd_m = eval_out["command_metrics"]
    ep_m = eval_out["epoch_metrics"]

    meta_payload = {
        "appliance": appliance,
        "model_name": model_name,
        "display_name": MODEL_REGISTRY[model_name]["display_name"],
        "runtime_engine": runtime_engine,
        "debug_mode": debug_mode,
        "split_strategy": prep.split_strategy,
        "channels": prep.channels,
        "epoch_samples": prep.epoch_samples,
        "num_stimuli": prep.num_stimuli,
        "class_mapping": {str(k): v["code"] for k, v in APPLIANCE_METADATA[appliance]["commands"].items()},
        "calibration_temp": eval_out["calibration_temp"],
        "conformal_q_hat": eval_out["conformal_q_hat"],
        "weights_path": str(weights_path),
        "trained_at": now,
        "notes": notes,
    }
    meta_path = MODELS_DIR / f"{appliance}_{model_name}_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Persist to SQLite and CSVs
    insert_row(
        "training_runs",
        {
            "created_at": now,
            "appliance": appliance,
            "model_name": model_name,
            "runtime_engine": runtime_engine,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "debug_mode": int(debug_mode),
            "train_samples": int(prep.X_train.shape[0]),
            "val_samples": int(prep.X_val.shape[0]),
            "test_samples": int(prep.X_test.shape[0]),
            "best_val_acc": round(best_val_acc, 4),
            "training_time_sec": train_time_sec,
            "status": "completed",
            "history_json": json.dumps(history),
        },
    )
    insert_row(
        "model_metrics",
        {
            "created_at": now,
            "appliance": appliance,
            "model_name": model_name,
            "runtime_engine": runtime_engine,
            "debug_mode": int(debug_mode),
            "epoch_accuracy": ep_m["accuracy"],
            "epoch_precision": ep_m["precision"],
            "epoch_recall": ep_m["recall"],
            "epoch_f1": ep_m["f1_score"],
            "command_accuracy": cmd_m["accuracy"],
            "command_precision": cmd_m["precision"],
            "command_recall": cmd_m["recall"],
            "command_f1": cmd_m["f1_score"],
            "confusion_matrix_json": json.dumps(cmd_m["confusion_matrix"]),
            "training_time_sec": train_time_sec,
            "inference_time_ms": eval_out["block_inference_ms"],
            "calibration_temp": eval_out["calibration_temp"],
            "notes": notes,
        },
    )

    for h in history:
        append_csv_row(
            "training_history.csv",
            ["timestamp", "appliance", "model_name", "runtime_engine", "debug_mode", "epoch", "train_loss", "val_loss", "val_acc"],
            {
                "timestamp": now,
                "appliance": appliance,
                "model_name": model_name,
                "runtime_engine": runtime_engine,
                "debug_mode": debug_mode,
                "epoch": h["epoch"],
                "train_loss": h["train_loss"],
                "val_loss": h["val_loss"],
                "val_acc": h["val_acc"],
            },
        )

    append_csv_row(
        "model_metrics.csv",
        [
            "timestamp", "appliance", "model_name", "runtime_engine", "debug_mode",
            "split_strategy", "train_epochs_n", "test_epochs_n", "test_blocks_n",
            "epoch_accuracy", "epoch_f1", "command_accuracy", "command_precision",
            "command_recall", "command_f1", "calibration_temp", "conformal_q_hat",
            "training_time_sec", "block_inference_ms",
        ],
        {
            "timestamp": now,
            "appliance": appliance,
            "model_name": model_name,
            "runtime_engine": runtime_engine,
            "debug_mode": debug_mode,
            "split_strategy": prep.split_strategy,
            "train_epochs_n": int(prep.X_train.shape[0]),
            "test_epochs_n": int(prep.X_test.shape[0]),
            "test_blocks_n": cmd_m["support"],
            "epoch_accuracy": ep_m["accuracy"],
            "epoch_f1": ep_m["f1_score"],
            "command_accuracy": cmd_m["accuracy"],
            "command_precision": cmd_m["precision"],
            "command_recall": cmd_m["recall"],
            "command_f1": cmd_m["f1_score"],
            "calibration_temp": eval_out["calibration_temp"],
            "conformal_q_hat": eval_out["conformal_q_hat"],
            "training_time_sec": train_time_sec,
            "block_inference_ms": eval_out["block_inference_ms"],
        },
    )

    if progress_cb:
        progress_cb(1.0, f"Completed {model_name} for {appliance}")

    return {
        "appliance": appliance,
        "model_name": model_name,
        "runtime_engine": runtime_engine,
        "debug_mode": debug_mode,
        "split_strategy": prep.split_strategy,
        "train_samples": int(prep.X_train.shape[0]),
        "val_samples": int(prep.X_val.shape[0]),
        "test_samples": int(prep.X_test.shape[0]),
        "test_blocks": cmd_m["support"],
        "training_time_sec": train_time_sec,
        "epoch_metrics": ep_m,
        "command_metrics": cmd_m,
        "calibration_temp": eval_out["calibration_temp"],
        "conformal_q_hat": eval_out["conformal_q_hat"],
        "block_inference_ms": eval_out["block_inference_ms"],
        "history": history,
        "notes": notes,
    }
