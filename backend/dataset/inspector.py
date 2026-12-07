"""Dataset inspection logic across all appliance experiments and .mat files."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import APPLIANCE_METADATA
from backend.dataset.mat_loader import load_eeg_file, load_param_mat, load_raw_mat
from backend.dataset.scanner import DatasetScanResult, scan_dataset


def inspect_dataset(dataset_root: Optional[str] = None, verify_all_files: bool = True) -> Dict[str, Any]:
    """
    Inspect the dataset without modifying original files.
    Reads documentation, verifies .mat files, extracts channels/sampling/triggers/classes.
    """
    scan: DatasetScanResult = scan_dataset(dataset_root)

    docs_summary: Dict[str, str] = {}
    for rp in scan.readme_paths:
        p = Path(rp)
        try:
            rel = str(p.relative_to(Path(scan.dataset_root)))
        except Exception:
            rel = p.name
        docs_summary[rel] = p.read_text(encoding="utf-8", errors="replace").strip()

    total_participants = 0
    total_files = 0
    valid_eeg_files = 0
    aux_files = 0
    error_files: List[Dict[str, str]] = []
    unsupported_files: List[Dict[str, str]] = []
    appliance_details: Dict[str, Any] = {}

    for app_name, subjects in scan.appliances.items():
        meta = APPLIANCE_METADATA[app_name]
        total_participants += len(subjects)
        app_file_count = 0
        app_valid_eeg = 0
        app_labeled_blocks = 0
        app_unlabeled_blocks = 0
        channel_counts = Counter()
        trigger_counts = Counter()
        target_counts = Counter()
        loader_counts = Counter()
        param_info: Dict[str, Any] = {}

        for sf in subjects:
            # Param files
            for pf in sf.param_files:
                app_file_count += 1
                total_files += 1
                try:
                    if not param_info:
                        param_info = load_param_mat(Path(pf))
                    aux_files += 1
                except Exception as exc:
                    error_files.append({"file": pf, "error": str(exc)})

            # Calibration files
            for cf in sf.cal_files:
                app_file_count += 1
                total_files += 1
                try:
                    if verify_all_files:
                        load_raw_mat(Path(cf))
                    aux_files += 1
                except Exception as exc:
                    error_files.append({"file": cf, "error": str(exc)})

            # Combined + split training + testing files
            all_eeg_paths = sf.combined_training_files + sf.training_files + sf.testing_files
            effective_train_set = set(sf.effective_training_files())

            for ef in all_eeg_paths:
                app_file_count += 1
                total_files += 1
                if not verify_all_files and ef not in effective_train_set and ef not in sf.testing_files[:1]:
                    continue
                loaded = load_eeg_file(Path(ef), load_arrays=False)
                loader_counts[loaded.loader_used] += 1
                if loaded.status == "ok":
                    app_valid_eeg += 1
                    valid_eeg_files += 1
                    channel_counts[loaded.channel_count] += 1
                    for t in loaded.unique_triggers:
                        trigger_counts[str(t)] += 1
                    # Count unique blocks (avoid double counting combined+split Training.mat)
                    if ef in effective_train_set or ef in sf.testing_files:
                        for b in loaded.blocks:
                            if b.has_valid_target and b.target_stimulus is not None:
                                app_labeled_blocks += 1
                                target_counts[str(b.target_stimulus)] += 1
                            else:
                                app_unlabeled_blocks += 1
                elif loaded.status == "unsupported":
                    unsupported_files.append({"file": ef, "error": loaded.error_message or "unsupported"})
                else:
                    error_files.append({"file": ef, "error": loaded.error_message or "load error"})

        sampling_hz = param_info.get("Fs", 500)
        downsample_hz = param_info.get("dFs", 125)
        named_channels = param_info.get("Ch", meta.get("eeg_channels_named", []))

        appliance_details[app_name] = {
            "display_name": meta["display_name"],
            "participants": len(subjects),
            "total_mat_files": app_file_count,
            "valid_eeg_files": app_valid_eeg,
            "training_subjects": sum(1 for s in subjects if len(s.effective_training_files()) > 0),
            "testing_subjects": sum(1 for s in subjects if len(s.testing_files) > 0),
            "labeled_blocks": app_labeled_blocks,
            "unlabeled_blocks": app_unlabeled_blocks,
            "channels_observed": dict(channel_counts),
            "named_channels": named_channels,
            "sampling_frequency_hz": sampling_hz,
            "downsampled_frequency_hz": downsample_hz,
            "trigger_codes_present_in_files": dict(sorted(trigger_counts.items(), key=lambda x: int(x[0]))),
            "target_class_distribution": dict(sorted(target_counts.items(), key=lambda x: int(x[0]))),
            "command_classes": {str(k): v for k, v in meta["commands"].items()},
            "paradigm_note": meta["paradigm_note"],
            "risk_level": meta["risk_level"],
            "loaders_used": dict(loader_counts),
        }

    return {
        "dataset_root": scan.dataset_root,
        "total_participants": total_participants,
        "num_appliance_experiments": len(appliance_details),
        "total_files": total_files,
        "valid_eeg_files": valid_eeg_files,
        "auxiliary_files": aux_files,
        "error_files_count": len(error_files),
        "unsupported_files_count": len(unsupported_files),
        "error_files": error_files[:50],
        "unsupported_files": unsupported_files[:50],
        "missing_appliances": scan.missing_appliances,
        "non_standard_files": scan.non_standard_files[:50],
        "sampling_frequency_hz": 500,
        "downsampled_frequency_hz": 125,
        "trigger_legend": {
            "11": "Block start",
            "12": "Stimulation start",
            "13": "Block end",
            "1-6": "Stimulus type flash (between 11 and 12 indicates target stimulus)",
        },
        "appliances": appliance_details,
        "documentation": docs_summary,
    }
