"""Confidence gating module with configurable calibrated thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from backend.config import RuntimeSettings
from backend.training.metrics import conformal_prediction_set, predictive_entropy


@dataclass
class ConfidenceAssessment:
    predicted_stimulus: int
    confidence: float
    category: str  # HIGH | MEDIUM | LOW
    accepted_for_risk_check: bool
    action_status: str  # ACCEPTED | REQUEST_MORE_TRIALS_OR_CONFIRM | REJECTED
    reason: str
    entropy: float
    conformal_set: List[int]


def evaluate_confidence_gating(
    calibrated_probs: np.ndarray,
    stability_score: float,
    settings: RuntimeSettings,
    q_hat: float = 0.90,
    trials_exhausted: bool = False,
) -> ConfidenceAssessment:
    """
    Apply configurable confidence gating on calibrated command probabilities:
    - High (>= confidence_high): check stability -> proceed to risk assessment
    - Medium (confidence_medium .. confidence_high): request more trials or confirmation
    - Low (< confidence_medium): reject prediction immediately
    """
    best_idx = int(np.argmax(calibrated_probs))
    predicted_stimulus = best_idx + 1
    conf = float(calibrated_probs[best_idx])
    ent = round(predictive_entropy(calibrated_probs), 4)
    cset = conformal_prediction_set(calibrated_probs, q_hat=q_hat, num_stimuli=len(calibrated_probs))

    if conf >= settings.confidence_high:
        category = "HIGH"
        if stability_score >= 0.65:
            accepted = True
            action_status = "ACCEPTED"
            reason = (
                f"High calibrated confidence ({conf:.2%} >= {settings.confidence_high:.0%}) "
                f"with stable predictions ({stability_score:.0%}). Proceeding to risk assessment."
            )
        else:
            accepted = False
            action_status = "REQUEST_MORE_TRIALS_OR_CONFIRM"
            reason = (
                f"High confidence ({conf:.2%}) but low trial-to-trial stability ({stability_score:.0%}). "
                f"Requires additional trials or confirmation."
            )
    elif conf >= settings.confidence_medium:
        category = "MEDIUM"
        if trials_exhausted:
            accepted = True
            action_status = "REQUEST_MORE_TRIALS_OR_CONFIRM"
            reason = (
                f"Medium calibrated confidence ({conf:.2%} in [{settings.confidence_medium:.0%}, {settings.confidence_high:.0%})) "
                f"at trial limit; explicit confirmation required."
            )
        else:
            accepted = False
            action_status = "REQUEST_MORE_TRIALS_OR_CONFIRM"
            reason = (
                f"Medium calibrated confidence ({conf:.2%}); requesting more EEG trials or user confirmation."
            )
    else:
        category = "LOW"
        accepted = False
        action_status = "REJECTED"
        reason = (
            f"Low calibrated confidence ({conf:.2%} < {settings.confidence_medium:.0%}); "
            f"command rejected to prevent false actuation."
        )

    return ConfidenceAssessment(
        predicted_stimulus=predicted_stimulus,
        confidence=round(conf, 4),
        category=category,
        accepted_for_risk_check=accepted,
        action_status=action_status,
        reason=reason,
        entropy=ent,
        conformal_set=cset,
    )
