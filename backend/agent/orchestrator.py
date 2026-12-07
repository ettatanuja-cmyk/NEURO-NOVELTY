"""Central NeuroHome Agent Orchestrator implementing the full 12-stage agentic loop."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from backend.agent.context import build_agent_context
from backend.agent.executor import execute_approved_action
from backend.agent.memory import save_memory_episode
from backend.agent.perception import perceive_eeg_signal
from backend.agent.planner import create_initial_plan, generate_explanation
from backend.agent.reflection import reflect_on_outcome
from backend.agent.tools import AgentToolContext, ToolExecutorRegistry
from backend.config import RuntimeSettings
from backend.database.database import append_csv_row, insert_row, query_rows, utc_now_iso


def run_agent_orchestrator(
    appliance: str,
    model_name: str,
    eeg_file_path: Path,
    settings: RuntimeSettings,
    block_index: int = 0,
    user_confirmed: bool = False,
    max_trials: Optional[int] = None,
    existing_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the complete NeuroHome Agentic AI workflow:
    OBSERVE -> UNDERSTAND -> RETRIEVE MEMORY -> PLAN -> CALL TOOLS -> CHECK RISK
    -> SAFETY VALIDATION -> EXECUTE SIMULATED COMMAND -> VERIFY RESULT -> REFLECT -> UPDATE MEMORY -> FINISH
    """
    session_id = f"agt_{uuid.uuid4().hex[:12]}"
    ctx = AgentToolContext(
        session_id=session_id,
        appliance=appliance,
        model_name=model_name,
        eeg_file_path=eeg_file_path,
        block_index=block_index,
        settings=settings,
        user_confirmed=user_confirmed,
        latest_prediction=existing_prediction,
    )
    registry = ToolExecutorRegistry(ctx)

    # 1. OBSERVE & UNDERSTAND (EEG Perception)
    pred_summary = registry.call("get_eeg_prediction", max_trials=max_trials)
    conf_info = registry.call("get_prediction_confidence")
    stab_info = registry.call("get_prediction_stability")
    perception = perceive_eeg_signal(ctx.latest_prediction, conf_info, stab_info)

    # 2. RETRIEVE MEMORY & CONTEXT
    app_state = registry.call("get_appliance_state")
    cmd_hist = registry.call("get_command_history", limit=10)
    agent_context = build_agent_context(appliance, app_state, cmd_hist, user_confirmed=user_confirmed)

    # 3. PLAN
    plan = create_initial_plan(perception, agent_context)

    # 4. CALL TOOLS (Replan / Request more trials if initial medium/unstable & trials remain)
    if (
        conf_info["category"] == "MEDIUM"
        or (conf_info["category"] == "HIGH" and stab_info["stability_score"] < 0.65)
    ) and pred_summary["trials_used"] < pred_summary["max_trials_available"]:
        expanded = registry.call("request_more_trials")
        if expanded.get("expanded"):
            conf_info = registry.call("get_prediction_confidence")
            stab_info = registry.call("get_prediction_stability")
            perception = perceive_eeg_signal(ctx.latest_prediction, conf_info, stab_info)

    # 5. CHECK RISK (Independent Risk Engine)
    risk_res = registry.call("evaluate_appliance_risk")

    # 6. SAFETY VALIDATION (Independent Safety Validator — cannot be overridden)
    safety_res = registry.call("validate_command")

    # If safety validator says REQUEST_MORE_DATA and trials still remain, expand once more (replanning)
    if safety_res["decision"] == "REQUEST_MORE_DATA":
        expanded = registry.call("request_more_trials", target_trials=ctx.latest_prediction["max_trials_available"])
        if expanded.get("expanded"):
            conf_info = registry.call("get_prediction_confidence")
            stab_info = registry.call("get_prediction_stability")
            perception = perceive_eeg_signal(ctx.latest_prediction, conf_info, stab_info)
            risk_res = registry.call("evaluate_appliance_risk")
            safety_res = registry.call("validate_command")

    # 7. EXECUTE SIMULATED COMMAND (only if safety approved)
    exec_res = execute_approved_action(registry, safety_res)

    # 8. VERIFY RESULT
    verify_res = registry.call("verify_simulated_result")

    # 9. REFLECT
    reflection = reflect_on_outcome(perception, safety_res, exec_res, verify_res)

    # 10. GENERATE TRANSPARENT EXPLANATION (LLM-assisted if configured, else rule_based_fallback)
    mode, explanation = generate_explanation(perception, risk_res, safety_res, exec_res, settings)

    # 11. UPDATE MEMORY
    registry.call("record_agent_decision", decision=safety_res["decision"], explanation=explanation)
    save_memory_episode(
        session_id=session_id,
        appliance=appliance,
        memory_type="session_reflection",
        summary=reflection["lesson"],
        payload={
            "goal": f"Safely interpret EEG command for {appliance}",
            "decision": safety_res["decision"],
            "mode": mode,
            "verified": verify_res["verified"],
        },
    )

    now = utc_now_iso()
    final_status = "completed" if safety_res["decision"] != "NEED_CONFIRMATION" else "awaiting_confirmation"
    insert_row(
        "agent_sessions",
        {
            "session_id": session_id,
            "created_at": now,
            "updated_at": now,
            "appliance": appliance,
            "goal": f"Recognize and safely execute {appliance} EEG command",
            "mode": mode,
            "status": final_status,
            "final_decision": safety_res["decision"],
            "explanation": explanation,
            "plan_json": json.dumps(plan),
            "reflection_json": json.dumps(reflection),
        },
    )

    append_csv_row(
        "agent_history.csv",
        [
            "timestamp", "session_id", "appliance", "model_name", "mode",
            "predicted_command", "confidence", "risk_level", "final_decision",
            "executed", "tools_called_count", "reflection_status",
        ],
        {
            "timestamp": now,
            "session_id": session_id,
            "appliance": appliance,
            "model_name": model_name,
            "mode": mode,
            "predicted_command": perception["predicted_command"],
            "confidence": perception["confidence"],
            "risk_level": risk_res["risk_level"],
            "final_decision": safety_res["decision"],
            "executed": bool(exec_res.get("executed")),
            "tools_called_count": len(ctx.tool_logs),
            "reflection_status": reflection["reflection_status"],
        },
    )

    return {
        "session_id": session_id,
        "agent_status": final_status,
        "mode": mode,
        "goal": f"Recognize and safely execute {appliance} EEG command",
        "plan": plan,
        "active_tool": ctx.tool_logs[-1]["tool_name"] if ctx.tool_logs else None,
        "tools_called": ctx.tool_logs,
        "perception": perception,
        "prediction": ctx.latest_prediction,
        "risk_assessment": risk_res,
        "safety_decision": safety_res,
        "execution_result": exec_res,
        "verification_result": verify_res,
        "reflection": reflection,
        "agent_decision": safety_res["decision"],
        "explanation": explanation,
        "memory_context": agent_context["recent_memories"],
    }


def get_latest_agent_status() -> Dict[str, Any]:
    sessions = query_rows("SELECT * FROM agent_sessions ORDER BY id DESC LIMIT 1")
    if not sessions:
        return {
            "agent_status": "idle",
            "mode": "rule_based_fallback",
            "goal": "Awaiting EEG signal input",
            "plan": [],
            "tools_called": [],
            "reflection": None,
        }
    s = sessions[0]
    tools = query_rows(
        "SELECT step_index, tool_name, args_json, result_json, status, created_at FROM agent_tool_calls WHERE session_id = ? ORDER BY step_index ASC",
        (s["session_id"],),
    )
    return {
        "session_id": s["session_id"],
        "agent_status": s["status"],
        "mode": s["mode"],
        "appliance": s["appliance"],
        "goal": s["goal"],
        "final_decision": s["final_decision"],
        "explanation": s["explanation"],
        "plan": json.loads(s["plan_json"]),
        "reflection": json.loads(s["reflection_json"]),
        "tools_called": [
            {
                "step_index": t["step_index"],
                "tool_name": t["tool_name"],
                "args": json.loads(t["args_json"]),
                "result": json.loads(t["result_json"]),
                "status": t["status"],
                "timestamp": t["created_at"],
            }
            for t in tools
        ],
        "updated_at": s["updated_at"],
    }


def get_agent_history(limit: int = 20) -> list[Dict[str, Any]]:
    rows = query_rows("SELECT * FROM agent_sessions ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        out.append({
            "session_id": r["session_id"],
            "created_at": r["created_at"],
            "appliance": r["appliance"],
            "goal": r["goal"],
            "mode": r["mode"],
            "status": r["status"],
            "final_decision": r["final_decision"],
            "explanation": r["explanation"],
            "reflection": json.loads(r["reflection_json"]),
        })
    return out
