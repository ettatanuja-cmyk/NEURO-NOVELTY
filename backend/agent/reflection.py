"""F. Agent Reflection module verifying outcomes and advising retry/finish."""
from __future__ import annotations

from typing import Any, Dict


def reflect_on_outcome(
    perception: Dict[str, Any],
    safety: Dict[str, Any],
    execution: Dict[str, Any] | None,
    verification: Dict[str, Any],
) -> Dict[str, Any]:
    decision = safety["decision"]
    if decision == "EXECUTE" and verification.get("verified"):
        status = "SUCCESS"
        should_retry = False
        lesson = f"Executed {perception['predicted_command']} safely and verified state '{verification.get('observed_state')}'."
    elif decision == "NEED_CONFIRMATION":
        status = "AWAITING_CONFIRMATION"
        should_retry = False
        lesson = f"Paused safely before actuating {perception['appliance']}; awaiting explicit user confirmation."
    elif decision == "REQUEST_MORE_DATA":
        status = "INSUFFICIENT_EVIDENCE"
        should_retry = True
        lesson = "EEG evidence remained inconclusive; additional trials recommended."
    else:
        status = "BLOCKED_OR_REJECTED"
        should_retry = False
        lesson = f"Blocked unsafe/uncertain command ({perception['predicted_command']}): {safety['reason']}"

    return {
        "reflection_status": status,
        "verified": bool(verification.get("verified", False)),
        "should_retry": should_retry,
        "lesson": lesson,
        "next_action": "WAIT_FOR_USER_CONFIRMATION" if decision == "NEED_CONFIRMATION" else "FINISH",
    }
