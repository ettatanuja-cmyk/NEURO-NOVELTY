"""B2. Context assembler combining appliance state, command history, and memory."""
from __future__ import annotations

from typing import Any, Dict

from backend.agent.memory import retrieve_relevant_memory


def build_agent_context(
    appliance: str,
    appliance_state: Dict[str, Any],
    command_history: Dict[str, Any],
    user_confirmed: bool,
) -> Dict[str, Any]:
    memories = retrieve_relevant_memory(appliance, limit=6)
    return {
        "appliance": appliance,
        "current_state": appliance_state["current_state"],
        "last_command": appliance_state["last_command"],
        "risk_level": appliance_state["risk_level"],
        "recent_commands": command_history.get("history", [])[:5],
        "recent_memories": [
            {"type": m["memory_type"], "summary": m["summary"], "created_at": m["created_at"]}
            for m in memories
        ],
        "user_confirmed": user_confirmed,
    }
