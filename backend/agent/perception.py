"""A. EEG Perception module for the NeuroHome Agent."""
from __future__ import annotations

from typing import Any, Dict


def perceive_eeg_signal(prediction: Dict[str, Any], confidence_info: Dict[str, Any], stability_info: Dict[str, Any]) -> Dict[str, Any]:
    uncertainty = round(1.0 - float(confidence_info["confidence"]), 4)
    return {
        "appliance": prediction["appliance"],
        "predicted_command": prediction["predicted_command"],
        "predicted_label": prediction["predicted_label"],
        "confidence": confidence_info["confidence"],
        "confidence_category": confidence_info["category"],
        "entropy": confidence_info["entropy"],
        "conformal_set": confidence_info["conformal_set"],
        "stability_score": stability_info["stability_score"],
        "trials_used": stability_info["trials_used"],
        "max_trials_available": prediction["max_trials_available"],
        "uncertainty": uncertainty,
        "summary": (
            f"Observed EEG intent '{prediction['predicted_command']}' for {prediction['appliance']} "
            f"with {confidence_info['confidence']:.2%} ({confidence_info['category']}) confidence "
            f"and {stability_info['stability_score']:.0%} trial stability."
        ),
    }
