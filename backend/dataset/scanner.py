"""Automatic dataset scanner supporting flexible directory layouts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from backend.config import APPLIANCE_METADATA, discover_dataset_root

APPLIANCE_ALIASES = {
    "airconditioner": "AirConditioner",
    "bluetoothspeaker": "BluetoothSpeaker",
    "doorlock": "Doorlock",
    "electriclight": "ElectricLight",
    "tv": "TV",
}


@dataclass
class SubjectFiles:
    subject_id: str
    subject_dir: str
    training_files: List[str] = field(default_factory=list)
    combined_training_files: List[str] = field(default_factory=list)
    testing_files: List[str] = field(default_factory=list)
    cal_files: List[str] = field(default_factory=list)
    param_files: List[str] = field(default_factory=list)
    other_files: List[str] = field(default_factory=list)

    def effective_training_files(self) -> List[str]:
        """
        Avoid double-counting when both combined Training.mat and split Training1..50.mat exist.
        Prefer split TrainingK.mat files when available, otherwise use combined Training.mat.
        """
        if self.training_files:
            return self.training_files
        return self.combined_training_files


@dataclass
class DatasetScanResult:
    dataset_root: str
    readme_paths: List[str]
    appliances: Dict[str, List[SubjectFiles]]
    missing_appliances: List[str]
    non_standard_files: List[str]


def _natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def scan_dataset(dataset_root: Optional[str] = None) -> DatasetScanResult:
    root = discover_dataset_root(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    readme_paths: List[str] = []
    for p in sorted(root.rglob("*.md")):
        readme_paths.append(str(p))

    appliances: Dict[str, List[SubjectFiles]] = {}
    non_standard_files: List[str] = []

    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        canonical = APPLIANCE_ALIASES.get(child.name.lower())
        if canonical is None:
            continue

        subj_list: List[SubjectFiles] = []
        for sub_dir in sorted([d for d in child.iterdir() if d.is_dir()], key=lambda d: _natural_key(d.name)):
            sf = SubjectFiles(subject_id=sub_dir.name, subject_dir=str(sub_dir))
            for fpath in sorted([f for f in sub_dir.iterdir() if f.is_file()], key=lambda f: _natural_key(f.name)):
                fname = fpath.name
                low = fname.lower()
                if not low.endswith(".mat"):
                    sf.other_files.append(str(fpath))
                    non_standard_files.append(str(fpath))
                    continue
                if low == "param.mat":
                    sf.param_files.append(str(fpath))
                elif low == "cal_sig.mat":
                    sf.cal_files.append(str(fpath))
                elif re.search(r"training\d+\.mat$", low):
                    sf.training_files.append(str(fpath))
                elif re.search(r"training\.mat$", low):
                    sf.combined_training_files.append(str(fpath))
                elif "test" in low:
                    sf.testing_files.append(str(fpath))
                else:
                    sf.other_files.append(str(fpath))
                    non_standard_files.append(str(fpath))
            subj_list.append(sf)

        appliances[canonical] = subj_list

    missing = [k for k in APPLIANCE_METADATA.keys() if k not in appliances]
    return DatasetScanResult(
        dataset_root=str(root),
        readme_paths=readme_paths,
        appliances=appliances,
        missing_appliances=missing,
        non_standard_files=non_standard_files,
    )
