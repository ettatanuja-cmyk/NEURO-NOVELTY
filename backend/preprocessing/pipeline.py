"""Reusable EEG preprocessing pipeline with participant-level & within-subject splits."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from backend.config import APPLIANCE_METADATA, MODELS_DIR, RuntimeSettings
from backend.dataset.mat_loader import load_eeg_file
from backend.dataset.scanner import scan_dataset
from backend.preprocessing.artifact_handling import clean_continuous_signal, handle_epoch_outliers
from backend.preprocessing.epoching import EpochedBlock, extract_block_epochs
from backend.preprocessing.filters import bandpass_filter, downsample_signal, notch_filter
from backend.preprocessing.normalization import ChannelStandardizer


@dataclass
class PreparedDataset:
    appliance: str
    num_stimuli: int
    channels: int
    epoch_samples: int
    split_strategy: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_blocks: List[EpochedBlock]
    val_blocks: List[EpochedBlock]
    standardizer: ChannelStandardizer
    preprocessing_config: Dict[str, Any]
    train_subjects: List[str] = field(default_factory=list)
    val_subjects: List[str] = field(default_factory=list)
    test_subjects: List[str] = field(default_factory=list)
    skipped_files: List[Dict[str, str]] = field(default_factory=list)


def preprocess_continuous_signal(signal: np.ndarray, settings: RuntimeSettings) -> np.ndarray:
    sig = clean_continuous_signal(signal)
    sig = bandpass_filter(
        sig,
        fs=settings.sampling_rate_hz,
        low_hz=settings.bandpass_low_hz,
        high_hz=settings.bandpass_high_hz,
    )
    if settings.apply_notch:
        sig = notch_filter(sig, fs=settings.sampling_rate_hz, notch_hz=settings.notch_freq_hz)
    sig = downsample_signal(sig, orig_fs=settings.sampling_rate_hz, target_fs=settings.downsample_rate_hz)
    return sig


def preprocess_single_file(
    file_path: Path,
    appliance: str,
    settings: RuntimeSettings,
    subject_id: str = "uploaded",
    expected_channels: Optional[int] = None,
) -> Tuple[List[EpochedBlock], Dict[str, Any]]:
    """Load, filter, epoch, and clean a single .mat EEG file for training or inference."""
    meta = APPLIANCE_METADATA[appliance]
    num_stimuli = meta["num_stimuli"]
    loaded = load_eeg_file(file_path, load_arrays=True)
    if loaded.status != "ok" or loaded.signal is None or loaded.trigger is None:
        raise ValueError(loaded.error_message or f"Failed to load {file_path}")

    sig = loaded.signal
    if expected_channels is not None and sig.shape[0] != expected_channels:
        raise ValueError(
            f"Channel mismatch for {appliance}: expected {expected_channels}, got {sig.shape[0]}"
        )

    proc_sig = preprocess_continuous_signal(sig, settings)
    blocks = extract_block_epochs(
        proc_sig,
        loaded.blocks,
        subject_id=subject_id,
        source_file=str(file_path),
        num_stimuli=num_stimuli,
        orig_fs=settings.sampling_rate_hz,
        target_fs=settings.downsample_rate_hz,
        baseline_sec=settings.baseline_sec,
        post_sec=settings.epoch_post_sec,
    )
    for b in blocks:
        cleaned, _ = handle_epoch_outliers(b.epochs, z_threshold=settings.artifact_z_threshold, clip_outliers=True)
        # Label-free per-block channel standardization removes subject/session amplifier gain drift
        m = np.mean(cleaned, axis=(0, 2), keepdims=True)
        sd = np.std(cleaned, axis=(0, 2), keepdims=True) + 1e-6
        b.epochs = ((cleaned - m) / sd).astype(np.float32)

    info = {
        "file": str(file_path),
        "loader_used": loaded.loader_used,
        "channels": int(proc_sig.shape[0]),
        "orig_samples": loaded.num_samples,
        "downsampled_samples": int(proc_sig.shape[1]),
        "num_blocks": len(blocks),
        "sampling_rate_hz": settings.sampling_rate_hz,
        "downsample_rate_hz": settings.downsample_rate_hz,
        "bandpass_hz": [settings.bandpass_low_hz, settings.bandpass_high_hz],
    }
    return blocks, info


def _blocks_to_xy(blocks: List[EpochedBlock]) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for b in blocks:
        mask = b.erp_labels >= 0
        if np.any(mask):
            xs.append(b.epochs[mask])
            ys.append(b.erp_labels[mask])
    if not xs:
        return np.zeros((0, 0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0).astype(np.int64)


def prepare_appliance_dataset(
    appliance: str,
    settings: RuntimeSettings,
    split_mode: str = "auto",
    max_subjects: Optional[int] = None,
    max_files_per_subject: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> PreparedDataset:
    """
    Build train/val/test ERP epoch datasets and block-level test sequences
    without data leakage (standardizer fitted strictly on training split).
    """
    if appliance not in APPLIANCE_METADATA:
        raise ValueError(f"Unknown appliance: {appliance}")

    meta = APPLIANCE_METADATA[appliance]
    expected_channels = meta["channels_expected"]
    scan = scan_dataset(settings.dataset_root)
    subjects = scan.appliances.get(appliance, [])
    if not subjects:
        raise ValueError(f"No subjects found for {appliance} in {scan.dataset_root}")

    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    skipped: List[Dict[str, str]] = []
    train_blocks: List[EpochedBlock] = []
    val_blocks: List[EpochedBlock] = []
    test_blocks: List[EpochedBlock] = []
    train_subs: List[str] = []
    val_subs: List[str] = []
    test_subs: List[str] = []

    has_labeled_train_files = sum(len(s.effective_training_files()) for s in subjects) > 0

    def _load_files(file_list: List[str], sub_id: str) -> List[EpochedBlock]:
        out: List[EpochedBlock] = []
        subset = file_list[:max_files_per_subject] if max_files_per_subject else file_list
        for fp in subset:
            try:
                blks, _ = preprocess_single_file(
                    Path(fp),
                    appliance=appliance,
                    settings=settings,
                    subject_id=sub_id,
                    expected_channels=expected_channels,
                )
                for b in blks:
                    if b.target_stimulus is not None:
                        out.append(b)
            except Exception as exc:
                skipped.append({"file": fp, "error": str(exc)})
        return out

    # Decide split strategy honestly based on dataset structure
    if split_mode == "cross_subject" or appliance == "BluetoothSpeaker" or not has_labeled_train_files:
        # Participant-level split across subjects that have labeled blocks
        split_strategy = "participant_level_cross_subject"
        if appliance == "BluetoothSpeaker":
            labeled_subjects = [s for s in subjects if len(s.testing_files) > 0]
            file_getter = lambda s: s.testing_files
        elif appliance == "AirConditioner":
            labeled_subjects = [s for s in subjects if len(s.effective_training_files()) > 0]
            file_getter = lambda s: s.effective_training_files()
        else:
            labeled_subjects = [s for s in subjects if len(s.effective_training_files()) > 0 or len(s.testing_files) > 0]
            file_getter = lambda s: s.effective_training_files() if s.effective_training_files() else s.testing_files

        n_sub = len(labeled_subjects)
        if n_sub < 2:
            raise ValueError(f"Insufficient labeled subjects ({n_sub}) for {appliance}")

        n_test = max(1, int(round(0.2 * n_sub)))
        n_val = max(1, int(round(0.15 * n_sub))) if n_sub >= 3 else 0
        n_train = max(1, n_sub - n_test - n_val)
        tr_list = labeled_subjects[:n_train]
        va_list = labeled_subjects[n_train:n_train + n_val]
        te_list = labeled_subjects[n_train + n_val:]
        if not va_list:
            va_list = tr_list[-1:]

        total_steps = len(labeled_subjects)
        done = 0
        for s in tr_list:
            train_blocks.extend(_load_files(file_getter(s), s.subject_id))
            train_subs.append(s.subject_id)
            done += 1
            if progress_cb:
                progress_cb(done / max(1, total_steps), f"Preprocessed train subject {s.subject_id}")
        for s in va_list:
            if s.subject_id in train_subs:
                # Carve last 20% of blocks of that subject if <3 subjects
                sub_blks = [b for b in train_blocks if b.subject_id == s.subject_id]
                cut = max(1, int(0.8 * len(sub_blks)))
                val_blocks.extend(sub_blks[cut:])
                train_blocks = [b for b in train_blocks if b.subject_id != s.subject_id] + sub_blks[:cut]
            else:
                val_blocks.extend(_load_files(file_getter(s), s.subject_id))
                done += 1
                if progress_cb:
                    progress_cb(done / max(1, total_steps), f"Preprocessed val subject {s.subject_id}")
            val_subs.append(s.subject_id)
        for s in te_list:
            test_blocks.extend(_load_files(file_getter(s), s.subject_id))
            test_subs.append(s.subject_id)
            done += 1
            if progress_cb:
                progress_cb(done / max(1, total_steps), f"Preprocessed test subject {s.subject_id}")
    else:
        # Doorlock, ElectricLight, TV, AirConditioner: within-subject train/val/test split
        split_strategy = "within_subject_official_train_test_split"
        if appliance == "AirConditioner":
            # AirConditioner Testing files lack target triggers; use 70/15/15 block split on labeled subjects
            labeled_subs = [s for s in subjects if len(s.effective_training_files()) > 0]
            total_steps = len(labeled_subs)
            for idx, s in enumerate(labeled_subs):
                blks = _load_files(s.effective_training_files(), s.subject_id)
                n_b = len(blks)
                c1 = max(1, int(0.70 * n_b))
                c2 = max(c1 + 1, int(0.85 * n_b))
                train_blocks.extend(blks[:c1])
                val_blocks.extend(blks[c1:c2])
                test_blocks.extend(blks[c2:])
                train_subs.append(s.subject_id)
                val_subs.append(s.subject_id)
                test_subs.append(s.subject_id)
                if progress_cb:
                    progress_cb((idx + 1) / max(1, total_steps), f"Preprocessed subject {s.subject_id}")
        else:
            labeled_subs = [s for s in subjects if len(s.effective_training_files()) > 0 and len(s.testing_files) > 0]
            total_steps = len(labeled_subs)
            for idx, s in enumerate(labeled_subs):
                tr_blks = _load_files(s.effective_training_files(), s.subject_id)
                te_blks = _load_files(s.testing_files, s.subject_id)
                if len(tr_blks) >= 5:
                    cut = max(1, int(0.85 * len(tr_blks)))
                    train_blocks.extend(tr_blks[:cut])
                    val_blocks.extend(tr_blks[cut:])
                else:
                    train_blocks.extend(tr_blks)
                test_blocks.extend(te_blks)
                train_subs.append(s.subject_id)
                val_subs.append(s.subject_id)
                test_subs.append(s.subject_id)
                if progress_cb:
                    progress_cb((idx + 1) / max(1, total_steps), f"Preprocessed subject {s.subject_id}")

    X_train, y_train = _blocks_to_xy(train_blocks)
    X_val, y_val = _blocks_to_xy(val_blocks)
    X_test, y_test = _blocks_to_xy(test_blocks)

    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError(f"Insufficient labeled epochs for {appliance}: train={X_train.shape[0]}, test={X_test.shape[0]}")
    if X_val.shape[0] == 0:
        # Split 15% of train epochs if val empty
        cut = max(1, int(0.85 * X_train.shape[0]))
        X_val, y_val = X_train[cut:], y_train[cut:]
        X_train, y_train = X_train[:cut], y_train[:cut]

    # Fit standardizer STRICTLY on training epochs
    standardizer = ChannelStandardizer().fit(X_train)
    X_train = standardizer.transform(X_train)
    X_val = standardizer.transform(X_val)
    X_test = standardizer.transform(X_test)
    for b in val_blocks:
        b.epochs = standardizer.transform(b.epochs)
    for b in test_blocks:
        b.epochs = standardizer.transform(b.epochs)

    prep_cfg = {
        "appliance": appliance,
        "num_stimuli": meta["num_stimuli"],
        "channels": int(X_train.shape[1]),
        "epoch_samples": int(X_train.shape[2]),
        "sampling_rate_hz": settings.sampling_rate_hz,
        "downsample_rate_hz": settings.downsample_rate_hz,
        "bandpass_low_hz": settings.bandpass_low_hz,
        "bandpass_high_hz": settings.bandpass_high_hz,
        "apply_notch": settings.apply_notch,
        "notch_freq_hz": settings.notch_freq_hz,
        "baseline_sec": settings.baseline_sec,
        "epoch_post_sec": settings.epoch_post_sec,
        "split_strategy": split_strategy,
        "train_subjects": train_subs,
        "val_subjects": val_subs,
        "test_subjects": test_subs,
        "standardizer": standardizer.to_dict(),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / f"{appliance}_preprocessing.json").write_text(json.dumps(prep_cfg, indent=2), encoding="utf-8")

    return PreparedDataset(
        appliance=appliance,
        num_stimuli=meta["num_stimuli"],
        channels=int(X_train.shape[1]),
        epoch_samples=int(X_train.shape[2]),
        split_strategy=split_strategy,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        test_blocks=test_blocks,
        val_blocks=val_blocks,
        standardizer=standardizer,
        preprocessing_config=prep_cfg,
        train_subjects=train_subs,
        val_subjects=val_subs,
        test_subjects=test_subs,
        skipped_files=skipped,
    )
