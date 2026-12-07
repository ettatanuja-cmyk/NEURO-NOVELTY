"""Independent appliance-specific risk engine (cannot be overridden by the agent)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from backend.config import APPLIANCE_METADATA, RuntimeSettings


@dataclass
class RiskAssessment:
    appliance: str
    command_code: str
    risk_level: str  # LOW | MEDIUM | HIGH
    required_confidence: float
    required_stability: float
    requires_confirmation: bool
    is_dummy_stimulus: bool
    risk_score: float
    factors: List[str]
    explanation: str


def assess_appliance_risk(
    appliance: str,
    command_code: str,
    confidence: float,
    stability_score: float,
    current_state: str,
    command_history: List[Dict[str, Any]],
    settings: RuntimeSettings,
) -> RiskAssessment:
    if appliance not in APPLIANCE_METADATA:
        raise ValueError(f"Unknown appliance: {appliance}")

    base_risk = settings.risk_levels.get(appliance, APPLIANCE_METADATA[appliance]["risk_level"]).upper()
    is_dummy = command_code.startswith("DUMMY_")
    factors: List[str] = []

    if base_risk == "HIGH":
        req_conf = settings.high_risk_min_confidence
        req_stab = 0.70
        req_confirm = settings.require_confirmation_for_high_risk
        risk_score = 0.85
        factors.append(f"{appliance} is configured as HIGH risk.")
    elif base_risk == "MEDIUM":
        req_conf = settings.medium_risk_min_confidence
        req_stab = 0.65
        req_confirm = confidence < settings.confidence_high
        risk_score = 0.50
        factors.append(f"{appliance} is configured as MEDIUM risk.")
    else:
        req_conf = settings.low_risk_min_confidence
        req_stab = 0.60
        req_confirm = confidence < settings.confidence_high
        risk_score = 0.20
        factors.append(f"{appliance} is configured as LOW risk.")

    if command_code == "UNLOCK":
        risk_score = min(1.0, risk_score + 0.10)
        req_confirm = True
        factors.append("Door Lock UNLOCK action increases security exposure and mandates confirmation.")

    if is_dummy:
        factors.append("Predicted stimulus corresponds to an auxiliary/dummy stimulus with no physical action.")

    # Check rapid repeated commands in recent history
    recent_same = sum(
        1 for h in command_history[:3]
        if h.get("appliance") == appliance and h.get("command_code") == command_code and h.get("executed")
    )
    if recent_same >= 2:
        factors.append(f"Command {command_code} was already executed {recent_same} times recently.")

    if current_state == "UNLOCKED" and command_code == "UNLOCK":
        factors.append("Door Lock is already in UNLOCKED state.")

    if confidence < req_conf:
        factors.append(f"Confidence {confidence:.2%} is below required {req_conf:.0%} for {base_risk} risk.")
    if stability_score < req_stab:
        factors.append(f"Trial stability {stability_score:.0%} is below required {req_stab:.0%}.")

    if base_risk == "HIGH":
        explanation = "Door Lock requires higher confidence, stable trials, and explicit user confirmation."
    elif base_risk == "MEDIUM":
        explanation = f"{APPLIANCE_METADATA[appliance]['display_name']} is medium risk; requires confident and stable EEG evidence."
    else:
        explanation = f"{APPLIANCE_METADATA[appliance]['display_name']} is low risk; executes when confidence and stability meet safety policy."

    return RiskAssessment(
        appliance=appliance,
        command_code=command_code,
        risk_level=base_risk,
        required_confidence=round(req_conf, 4),
        required_stability=round(req_stab, 4),
        requires_confirmation=req_confirm,
        is_dummy_stimulus=is_dummy,
        risk_score=round(risk_score, 4),
        factors=factors,
        explanation=explanation,
    )
