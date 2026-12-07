"""Software-only simulated appliance controller (never connects to physical hardware)."""
from __future__ import annotations

import json
from typing import Any, Dict

from backend.config import APPLIANCE_METADATA
from backend.database.database import get_conn, insert_row, utc_now_iso
from backend.safety.safety_validator import SafetyValidationResult
from backend.simulator.appliance_state import get_appliance_state, set_appliance_indicator


def _resolve_next_state(appliance: str, current_state: str, command_code: str, details: Dict[str, Any]) -> tuple[str, str, Dict[str, Any]]:
    meta = APPLIANCE_METADATA[appliance]
    new_details = dict(details)
    cmd_label = command_code
    target_state = current_state

    for _, info in meta["commands"].items():
        if info["code"] == command_code:
            cmd_label = info["label"]
            if info["target_state"] is not None:
                target_state = info["target_state"]
            break

    if appliance == "AirConditioner":
        temp = int(new_details.get("temperature_c") or 24)
        if command_code == "TEMP_UP":
            temp = min(30, temp + 1)
            target_state = "ON"
        elif command_code == "TEMP_DOWN":
            temp = max(16, temp - 1)
            target_state = "ON"
        new_details["temperature_c"] = temp

    return target_state, cmd_label, new_details


def _compute_indicator(appliance: str, new_state: str) -> str:
    if appliance == "Doorlock":
        return "active" if new_state == "UNLOCKED" else "inactive"
    return "active" if new_state in ("ON", "PLAYING", "DIMMED", "PAUSED") else "inactive"


def execute_simulated_appliance_command(
    appliance: str,
    command_code: str,
    safety_result: SafetyValidationResult,
    source: str = "agent_orchestrator",
) -> Dict[str, Any]:
    """
    Execute a simulated appliance command ONLY if `safety_result.approved` is True.
    """
    current = get_appliance_state(appliance)
    prev_state = current["current_state"]
    now = utc_now_iso()

    if not safety_result.approved:
        indicator = "needs_confirmation" if safety_result.decision == "NEED_CONFIRMATION" else "blocked"
        updated = set_appliance_indicator(appliance, indicator, note=safety_result.reason)
        insert_row(
            "appliance_command_history",
            {
                "created_at": now,
                "appliance": appliance,
                "command_code": command_code,
                "command_label": command_code,
                "previous_state": prev_state,
                "new_state": prev_state,
                "executed": 0,
                "safety_status": safety_result.decision,
                "source": source,
                "notes": safety_result.reason,
            },
        )
        return {
            "executed": False,
            "appliance": appliance,
            "command_code": command_code,
            "previous_state": prev_state,
            "new_state": prev_state,
            "safety_decision": safety_result.decision,
            "reason": safety_result.reason,
            "appliance_state": updated,
        }

    new_state, cmd_label, new_details = _resolve_next_state(
        appliance=appliance,
        current_state=prev_state,
        command_code=command_code,
        details=current["details"],
    )
    indicator = _compute_indicator(appliance, new_state)
    new_details["last_note"] = f"Simulated execution of {command_code} succeeded."

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE appliance_states
            SET current_state = ?, last_command = ?, status_indicator = ?, updated_at = ?, details_json = ?
            WHERE appliance = ?
            """,
            (new_state, command_code, indicator, now, json.dumps(new_details), appliance),
        )

    insert_row(
        "appliance_command_history",
        {
            "created_at": now,
            "appliance": appliance,
            "command_code": command_code,
            "command_label": cmd_label,
            "previous_state": prev_state,
            "new_state": new_state,
            "executed": 1,
            "safety_status": safety_result.decision,
            "source": source,
            "notes": safety_result.reason,
        },
    )

    updated_state = get_appliance_state(appliance)
    return {
        "executed": True,
        "appliance": appliance,
        "command_code": command_code,
        "command_label": cmd_label,
        "previous_state": prev_state,
        "new_state": new_state,
        "safety_decision": safety_result.decision,
        "reason": safety_result.reason,
        "appliance_state": updated_state,
    }
