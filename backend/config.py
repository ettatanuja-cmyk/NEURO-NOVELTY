"""Centralized configuration for NeuroHome."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
MODELS_DIR = PROJECT_ROOT / "models"
DATABASE_DIR = PROJECT_ROOT / "database"
RESULTS_DIR = BACKEND_DIR / "results"
SETTINGS_FILE = DATABASE_DIR / "runtime_settings.json"
DB_PATH = DATABASE_DIR / "neurohome.db"

for _d in (MODELS_DIR, DATABASE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def discover_dataset_root(explicit: Optional[str] = None) -> Path:
    """Locate the extracted Home-Appliance-Control dataset without modifying it."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.getenv("DATASET_ROOT")
    if env_path:
        p = Path(env_path)
        candidates.append(p if p.is_absolute() else PROJECT_ROOT / p)

    candidates.extend([
        PROJECT_ROOT / "Home-Appliance-Control-Dataset-main",
        PROJECT_ROOT / "datasets" / "Home-Appliance-Control-Dataset",
        PROJECT_ROOT / "datasets" / "Home-Appliance-Control-Dataset-main",
        PROJECT_ROOT / "datasets",
    ])
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            # Verify it contains appliance folders or nested dataset folder
            subdirs = {d.name.lower() for d in cand.iterdir() if d.is_dir()}
            if {"airconditioner", "doorlock", "tv"} & subdirs:
                return cand.resolve()
            for child in cand.iterdir():
                if child.is_dir():
                    c_subs = {d.name.lower() for d in child.iterdir() if d.is_dir()}
                    if {"airconditioner", "doorlock", "tv"} & c_subs:
                        return child.resolve()
    return (PROJECT_ROOT / "Home-Appliance-Control-Dataset-main").resolve()


# Verified paradigm metadata from dataset README.md and param.mat
# Note: The dataset README defines the paradigm function set per appliance and trigger codes 1..4 / 1..6.
# Exact 1-to-1 integer-to-icon mapping is not embedded inside .mat files, so NeuroHome maps
# stimulus index slots transparently and labels them clearly as dataset stimulus slots.
APPLIANCE_METADATA: Dict[str, Dict[str, Any]] = {
    "AirConditioner": {
        "display_name": "Air Conditioner",
        "folder_name": "AirConditioner",
        "num_stimuli": 4,
        "risk_level": "MEDIUM",
        "channels_expected": 25,
        "eeg_channels_named": [
            "FP1", "FPZ", "FP2", "F7", "F3", "FZ", "F4", "FC5",
            "FC1", "FC2", "FC6", "C3", "CZ", "C4", "CP5", "CP1",
            "CP2", "CP6", "P3", "PZ", "P4", "O1", "OZ", "O2",
        ],
        "states": ["OFF", "ON"],
        "default_state": "OFF",
        "commands": {
            1: {"code": "AC_ON", "label": "Power ON (Stimulus 1)", "target_state": "ON"},
            2: {"code": "AC_OFF", "label": "Power OFF (Stimulus 2)", "target_state": "OFF"},
            3: {"code": "TEMP_UP", "label": "Temp +1°C (Stimulus 3)", "target_state": "ON"},
            4: {"code": "TEMP_DOWN", "label": "Temp -1°C (Stimulus 4)", "target_state": "ON"},
        },
        "paradigm_note": "4-class AR (HoloLens) paradigm: on / off / + temperature / - temperature (stimuli 1-4).",
    },
    "BluetoothSpeaker": {
        "display_name": "Bluetooth Speaker",
        "folder_name": "BluetoothSpeaker",
        "num_stimuli": 6,
        "risk_level": "LOW",
        "channels_expected": 31,
        "eeg_channels_named": [],
        "states": ["OFF", "ON", "PLAYING", "PAUSED"],
        "default_state": "OFF",
        "commands": {
            1: {"code": "SPEAKER_ON", "label": "Power ON (Stimulus 1)", "target_state": "ON"},
            2: {"code": "SPEAKER_OFF", "label": "Power OFF (Stimulus 2)", "target_state": "OFF"},
            3: {"code": "PLAY", "label": "Play Audio (Stimulus 3)", "target_state": "PLAYING"},
            4: {"code": "PAUSE", "label": "Pause Audio (Stimulus 4)", "target_state": "PAUSED"},
            5: {"code": "NEXT_TRACK", "label": "Next Track (Stimulus 5)", "target_state": "PLAYING"},
            6: {"code": "PREV_TRACK", "label": "Previous Track (Stimulus 6)", "target_state": "PLAYING"},
        },
        "paradigm_note": "6-class paradigm: on / off / play / pause / next track / previous track (stimuli 1-6).",
    },
    "Doorlock": {
        "display_name": "Door Lock",
        "folder_name": "Doorlock",
        "num_stimuli": 4,
        "risk_level": "HIGH",
        "channels_expected": 31,
        "eeg_channels_named": [],
        "states": ["LOCKED", "UNLOCKED"],
        "default_state": "LOCKED",
        "commands": {
            1: {"code": "LOCK", "label": "Lock Door (Stimulus 1)", "target_state": "LOCKED"},
            2: {"code": "UNLOCK", "label": "Unlock Door (Stimulus 2)", "target_state": "UNLOCKED"},
            3: {"code": "DUMMY_3", "label": "Auxiliary / Non-Action Stimulus 3", "target_state": None},
            4: {"code": "DUMMY_4", "label": "Auxiliary / Non-Action Stimulus 4", "target_state": None},
        },
        "paradigm_note": "4-class LCD paradigm: lock / unlock plus 2 dummy stimuli to maintain 1:3 target-to-non-target ratio.",
    },
    "ElectricLight": {
        "display_name": "Electric Light",
        "folder_name": "ElectricLight",
        "num_stimuli": 4,
        "risk_level": "LOW",
        "channels_expected": 31,
        "eeg_channels_named": [],
        "states": ["OFF", "ON", "DIMMED"],
        "default_state": "OFF",
        "commands": {
            1: {"code": "LIGHT_ON", "label": "Light ON (Stimulus 1)", "target_state": "ON"},
            2: {"code": "LIGHT_OFF", "label": "Light OFF (Stimulus 2)", "target_state": "OFF"},
            3: {"code": "LIGHT_DIM", "label": "Dim Light (Stimulus 3)", "target_state": "DIMMED"},
            4: {"code": "DUMMY_4", "label": "Auxiliary / Non-Action Stimulus 4", "target_state": None},
        },
        "paradigm_note": "4-class LCD paradigm: on / off / dim plus 1 dummy stimulus to maintain 1:3 target-to-non-target ratio.",
    },
    "TV": {
        "display_name": "TV",
        "folder_name": "TV",
        "num_stimuli": 4,
        "risk_level": "LOW",
        "channels_expected": 31,
        "eeg_channels_named": [],
        "states": ["OFF", "ON"],
        "default_state": "OFF",
        "commands": {
            1: {"code": "TV_CH1", "label": "Channel 1 / TV Active (Stimulus 1)", "target_state": "ON"},
            2: {"code": "TV_CH2", "label": "Channel 2 / TV Active (Stimulus 2)", "target_state": "ON"},
            3: {"code": "TV_CH3", "label": "Channel 3 / TV Active (Stimulus 3)", "target_state": "ON"},
            4: {"code": "TV_OFF", "label": "TV Standby / Ch 4 (Stimulus 4)", "target_state": "OFF"},
        },
        "paradigm_note": "4-class Multiview TV LCD paradigm: 4 channel preview targets (stimuli 1-4).",
    },
}


@dataclass
class RuntimeSettings:
    dataset_root: str = str(discover_dataset_root())
    sampling_rate_hz: float = 500.0
    downsample_rate_hz: float = 125.0
    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 15.0
    notch_freq_hz: float = 60.0
    apply_notch: bool = False
    baseline_sec: float = 0.2
    epoch_post_sec: float = 0.6
    artifact_z_threshold: float = 6.0

    # Confidence gating
    confidence_high: float = 0.90
    confidence_medium: float = 0.70

    # Dynamic stopping
    min_trials: int = 3
    max_trials: int = 10
    stability_window: int = 2

    # Active model selection
    selected_model: str = "eegnet"

    # Risk policy per appliance (LOW / MEDIUM / HIGH)
    risk_levels: Dict[str, str] = field(default_factory=lambda: {
        "ElectricLight": "LOW",
        "TV": "LOW",
        "BluetoothSpeaker": "LOW",
        "AirConditioner": "MEDIUM",
        "Doorlock": "HIGH",
    })
    high_risk_min_confidence: float = 0.92
    medium_risk_min_confidence: float = 0.80
    low_risk_min_confidence: float = 0.75
    require_confirmation_for_high_risk: bool = True

    # Optional LLM settings (never sent to frontend with secret keys)
    llm_provider: str = "none"  # none | ollama | openai_compatible
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1"
    llm_enabled: bool = False


def load_settings() -> RuntimeSettings:
    defaults = RuntimeSettings()
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if hasattr(defaults, k):
                    setattr(defaults, k, v)
        except Exception:
            pass
    # Always verify dataset_root exists or fallback to discovery
    if not Path(defaults.dataset_root).exists():
        defaults.dataset_root = str(discover_dataset_root())
    return defaults


def save_settings(settings: RuntimeSettings) -> RuntimeSettings:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    return settings
