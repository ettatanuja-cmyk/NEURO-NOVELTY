"""E. Agent Execution helper."""
from __future__ import annotations

from typing import Any, Dict
from backend.agent.tools import ToolExecutorRegistry


def execute_approved_action(registry: ToolExecutorRegistry, safety_res: Dict[str, Any]) -> Dict[str, Any]:
    decision = safety_res["decision"]
    if decision == "EXECUTE" and safety_res["approved"]:
        return registry.call("execute_simulated_command")
    if decision == "NEED_CONFIRMATION":
        return registry.call("request_user_confirmation")
    if decision == "REJECT":
        return registry.call(
            "update_appliance_state",
            status_indicator="blocked",
            note=safety_res["reason"],
        )
    return {"executed": False, "decision": decision, "reason": safety_res["reason"]}
