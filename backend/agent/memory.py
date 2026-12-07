"""B. Session Memory store backed by SQLite."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from backend.database.database import insert_row, query_rows, utc_now_iso


def retrieve_relevant_memory(appliance: str, limit: int = 8) -> List[Dict[str, Any]]:
    return query_rows(
        "SELECT * FROM agent_memory WHERE appliance = ? ORDER BY id DESC LIMIT ?",
        (appliance, limit),
    )


def save_memory_episode(session_id: str, appliance: str, memory_type: str, summary: str, payload: Dict[str, Any]) -> int:
    return insert_row(
        "agent_memory",
        {
            "created_at": utc_now_iso(),
            "session_id": session_id,
            "appliance": appliance,
            "memory_type": memory_type,
            "summary": summary,
            "payload_json": json.dumps(payload, default=str),
        },
    )
