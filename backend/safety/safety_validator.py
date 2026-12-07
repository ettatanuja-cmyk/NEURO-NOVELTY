"""Deterministic Safety Validator (cannot be bypassed or overridden by Agentic AI)."""
from __future__ import annotations

from dataclasses import dataclass

from backend.config import RuntimeSettings
from backend.database.database import append_csv_row, insert_row, utc_now_iso
from backend.safety.risk_engine import RiskAssessment


@dataclass
class SafetyValidationResult:
    approved: bool
    decision: str  # EXECUTE | NEED_CONFIRMATION | REQUEST_MORE_DATA | REJECT
    reason: str
    requires_confirmation: bool
    blocked_by_safety: bool


def validate_command_safety(
    risk: RiskAssessment,
    confidence: float,
    confidence_category: str,
    stability_score: float,
    trials_used: int,
    max_trials_available: int,
    settings: RuntimeSettings,
    user_confirmed: bool = False,
    log_decision: bool = True,
) -> SafetyValidationResult:
    """
    Deterministic safety gate. The Agentic AI system cannot override this validator.
    """
    if risk.is_dummy_stimulus:
        res = SafetyValidationResult(
            approved=False,
            decision="REJECT",
            reason=f"Stimulus '{risk.command_code}' is a non-action oddball dummy stimulus; no appliance action permitted.",
            requires_confirmation=False,
            blocked_by_safety=True,
        )
    elif confidence_category == "LOW" or confidence < settings.confidence_medium:
        res = SafetyValidationResult(
            approved=False,
            decision="REJECT",
            reason=(
                f"Prediction rejected: calibrated confidence {confidence:.2%} is below minimum "
                f"safety threshold ({settings.confidence_medium:.0%})."
            ),
            requires_confirmation=False,
            blocked_by_safety=True,
        )
    elif confidence < risk.required_confidence:
        if trials_used < max_trials_available and confidence >= settings.confidence_medium:
            res = SafetyValidationResult(
                approved=False,
                decision="REQUEST_MORE_DATA",
                reason=(
                    f"Confidence {confidence:.2%} is below {risk.risk_level} risk requirement "
                    f"({risk.required_confidence:.0%}); request additional EEG trials."
                ),
                requires_confirmation=False,
                blocked_by_safety=True,
            )
        elif risk.requires_confirmation and confidence >= settings.confidence_medium:
            if user_confirmed:
                # High risk STILL enforces its minimum confidence floor even with confirmation!
                if risk.risk_level == "HIGH" and confidence < risk.required_confidence:
                    res = SafetyValidationResult(
                        approved=False,
                        decision="REJECT",
                        reason=(
                            f"Safety policy blocked {risk.appliance} {risk.command_code}: confidence {confidence:.2%} "
                            f"remains below strict HIGH-risk floor ({risk.required_confidence:.0%}) even after confirmation."
                        ),
                        requires_confirmation=False,
                        blocked_by_safety=True,
                    )
                else:
                    res = SafetyValidationResult(
                        approved=True,
                        decision="EXECUTE",
                        reason=f"User explicitly confirmed {risk.command_code} under {risk.risk_level}-risk policy.",
                        requires_confirmation=False,
                        blocked_by_safety=False,
                    )
            else:
                res = SafetyValidationResult(
                    approved=False,
                    decision="NEED_CONFIRMATION",
                    reason=(
                        f"{risk.appliance} ({risk.risk_level} risk) requires explicit user confirmation "
                        f"at confidence {confidence:.2%}."
                    ),
                    requires_confirmation=True,
                    blocked_by_safety=True,
                )
        else:
            res = SafetyValidationResult(
                approved=False,
                decision="REJECT",
                reason=(
                    f"Confidence {confidence:.2%} does not meet {risk.risk_level}-risk threshold "
                    f"({risk.required_confidence:.0%}) after {trials_used} trials."
                ),
                requires_confirmation=False,
                blocked_by_safety=True,
            )
    elif stability_score < risk.required_stability:
        if trials_used < max_trials_available:
            res = SafetyValidationResult(
                approved=False,
                decision="REQUEST_MORE_DATA",
                reason=(
                    f"Prediction stability ({stability_score:.0%}) below required {risk.required_stability:.0%}; "
                    f"more trials needed."
                ),
                requires_confirmation=False,
                blocked_by_safety=True,
            )
        else:
            res = SafetyValidationResult(
                approved=False,
                decision="REJECT",
                reason=f"Prediction stability ({stability_score:.0%}) remained unstable at trial limit.",
                requires_confirmation=False,
                blocked_by_safety=True,
            )
    elif risk.requires_confirmation and not user_confirmed:
        res = SafetyValidationResult(
            approved=False,
            decision="NEED_CONFIRMATION",
            reason=(
                f"{risk.appliance} ({risk.risk_level} risk) met confidence ({confidence:.2%}) and stability "
                f"({stability_score:.0%}), and requires explicit user confirmation before simulated execution."
            ),
            requires_confirmation=True,
            blocked_by_safety=False,
        )
    else:
        res = SafetyValidationResult(
            approved=True,
            decision="EXECUTE",
            reason=(
                f"Safety validated: {risk.command_code} on {risk.appliance} ({risk.risk_level} risk) "
                f"approved at {confidence:.2%} confidence and {stability_score:.0%} stability."
            ),
            requires_confirmation=False,
            blocked_by_safety=False,
        )

    if log_decision:
        now = utc_now_iso()
        insert_row(
            "risk_decisions",
            {
                "created_at": now,
                "appliance": risk.appliance,
                "command_code": risk.command_code,
                "risk_level": risk.risk_level,
                "confidence": confidence,
                "stability_score": stability_score,
                "safety_approved": int(res.approved),
                "requires_confirmation": int(res.requires_confirmation),
                "decision": res.decision,
                "reason": res.reason,
            },
        )
        append_csv_row(
            "risk_decisions.csv",
            [
                "timestamp", "appliance", "command_code", "risk_level", "confidence",
                "stability_score", "safety_approved", "requires_confirmation", "decision", "reason",
            ],
            {
                "timestamp": now,
                "appliance": risk.appliance,
                "command_code": risk.command_code,
                "risk_level": risk.risk_level,
                "confidence": confidence,
                "stability_score": stability_score,
                "safety_approved": res.approved,
                "requires_confirmation": res.requires_confirmation,
                "decision": res.decision,
                "reason": res.reason,
            },
        )
    return res
