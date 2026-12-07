"""Simulated smart home appliance state store backed by SQLite."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from backend.config import APPLIANCE_METADATA
from backend.database.database import get_conn, query_rows, utc_now_iso


def get_all_appliance_states() -> List[Dict[str, Any]]:
    rows = query_rows("SELECT * FROM appliance_states ORDER BY appliance")
    out: List[Dict[str, Any]] = []
    for r in rows:
        app_key = r["appliance"]
        meta = APPLIANCE_METADATA.get(app_key, {})
        details = json.loads(r["details_json"]) if r.get("details_json") else {}
        out.append({
            "appliance": app_key,
            "display_name": r["display_name"],
            "current_state": r["current_state"],
            "last_command": r["last_command"],
            "risk_level": r["risk_level"],
            "status_indicator": r["status_indicator"],
            "updated_at": r["updated_at"],
            "available_commands": [
                {"stimulus": k, **v} for k, v in meta.get("commands", {}).items()
            ],
            "possible_states": meta.get("states", []),
            "details": details,
        })
    return out


def get_appliance_state(appliance: str) -> Dict[str, Any]:
    rows = query_rows("SELECT * FROM appliance_states WHERE appliance = ?", (appliance,))
    if not rows:
        raise ValueError(f"Unknown appliance in simulator: {appliance}")
    r = rows[0]
    meta = APPLIANCE_METADATA[appliance]
    return {
        "appliance": r["appliance"],
        "display_name": r["display_name"],
        "current_state": r["current_state"],
        "last_command": r["last_command"],
        "risk_level": r["risk_level"],
        "status_indicator": r["status_indicator"],
        "updated_at": r["updated_at"],
        "available_commands": [{"stimulus": k, **v} for k, v in meta["commands"].items()],
        "details": json.loads(r["details_json"]) if r.get("details_json") else {},
    }


def set_appliance_indicator(appliance: str, status_indicator: str, note: str | None = None) -> Dict[str, Any]:
    """Update visual status indicator (e.g. 'needs_confirmation' or 'blocked') without changing physical state."""
    state = get_appliance_state(appliance)
    details = state["details"]
    if note:
        details["last_note"] = note
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            "UPDATE appliance_states SET status_indicator = ?, updated_at = ?, details_json = ? WHERE appliance = ?",
            (status_indicator, now, json.dumps(details), appliance),
        )
    return get_appliance_state(appliance)


def get_command_history(appliance: str | None = None, limit: int = 20) -> List[Dict[str, Any]]:
    if appliance:
        return query_rows(
            "SELECT * FROM appliance_command_history WHERE appliance = ? ORDER BY id DESC LIMIT ?",
            (appliance, limit),
        )
    return query_rows(
        "SELECT * FROM appliance_command_history ORDER BY id DESC LIMIT ?",
        (limit,),
    )
