"""Callable Agentic AI tools and controlled ToolRegistry for NeuroHome."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.config import RuntimeSettings
from backend.database.database import insert_row, query_rows, utc_now_iso
from backend.prediction.inference import run_eeg_inference
from backend.safety.risk_engine import RiskAssessment, assess_appliance_risk
from backend.safety.safety_validator import SafetyValidationResult, validate_command_safety
from backend.simulator.appliance_controller import execute_simulated_appliance_command
from backend.simulator.appliance_state import get_appliance_state, get_command_history, set_appliance_indicator


@dataclass
class AgentToolContext:
    session_id: str
    appliance: str
    model_name: str
    eeg_file_path: Path
    block_index: int
    settings: RuntimeSettings
    user_confirmed: bool = False
    latest_prediction: Optional[Dict[str, Any]] = None
    latest_risk: Optional[RiskAssessment] = None
    latest_safety: Optional[SafetyValidationResult] = None
    latest_execution: Optional[Dict[str, Any]] = None
    tool_logs: List[Dict[str, Any]] = field(default_factory=list)


class ToolExecutorRegistry:
    """Controlled tool dispatcher that executes and logs every agent tool call."""

    def __init__(self, ctx: AgentToolContext) -> None:
        self.ctx = ctx
        self._step = 0
        self._tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "get_eeg_prediction": self.get_eeg_prediction,
            "get_prediction_confidence": self.get_prediction_confidence,
            "get_prediction_stability": self.get_prediction_stability,
            "get_appliance_state": self.get_appliance_state,
            "get_command_history": self.get_command_history,
            "request_more_trials": self.request_more_trials,
            "evaluate_appliance_risk": self.evaluate_appliance_risk,
            "validate_command": self.validate_command,
            "request_user_confirmation": self.request_user_confirmation,
            "execute_simulated_command": self.execute_simulated_command,
            "update_appliance_state": self.update_appliance_state,
            "verify_simulated_result": self.verify_simulated_result,
            "record_agent_decision": self.record_agent_decision,
        }

    def call(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        if tool_name not in self._tools:
            raise ValueError(f"Unknown agent tool: {tool_name}")
        self._step += 1
        try:
            res = self._tools[tool_name](**kwargs)
            status = "ok"
        except Exception as exc:
            res = {"error": str(exc)}
            status = "error"

        now = utc_now_iso()
        entry = {
            "step_index": self._step,
            "tool_name": tool_name,
            "args": kwargs,
            "result": res,
            "status": status,
            "timestamp": now,
        }
        self.ctx.tool_logs.append(entry)
        insert_row(
            "agent_tool_calls",
            {
                "created_at": now,
                "session_id": self.ctx.session_id,
                "step_index": self._step,
                "tool_name": tool_name,
                "args_json": json.dumps(kwargs, default=str),
                "result_json": json.dumps(res, default=str),
                "status": status,
            },
        )
        return res

    # --- 13 Required Callable Tools ---

    def get_eeg_prediction(self, max_trials: Optional[int] = None) -> Dict[str, Any]:
        if self.ctx.latest_prediction is None or max_trials is not None:
            pred = run_eeg_inference(
                file_path=self.ctx.eeg_file_path,
                appliance=self.ctx.appliance,
                model_name=self.ctx.model_name,
                settings=self.ctx.settings,
                block_index=self.ctx.block_index,
                max_trials=max_trials,
            )
            self.ctx.latest_prediction = pred
        p = self.ctx.latest_prediction
        return {
            "prediction_id": p["prediction_id"],
            "appliance": p["appliance"],
            "predicted_stimulus": p["predicted_stimulus"],
            "predicted_command": p["predicted_command"],
            "predicted_label": p["predicted_label"],
            "trials_used": p["trials_used"],
            "max_trials_available": p["max_trials_available"],
            "probabilities": p["probabilities"],
        }

    def get_prediction_confidence(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        if not p:
            raise RuntimeError("No EEG prediction available yet")
        return {
            "confidence": p["confidence"],
            "category": p["confidence_category"],
            "entropy": p["entropy"],
            "conformal_set": p["conformal_set"],
            "prediction_status": p["prediction_status"],
        }

    def get_prediction_stability(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        if not p:
            raise RuntimeError("No EEG prediction available yet")
        return {
            "stability_score": p["stability_score"],
            "trials_used": p["trials_used"],
            "stopped_early": p["stopped_early"],
            "stopping_decision": p["stopping_decision"],
        }

    def get_appliance_state(self) -> Dict[str, Any]:
        return get_appliance_state(self.ctx.appliance)

    def get_command_history(self, limit: int = 10) -> Dict[str, Any]:
        rows = get_command_history(appliance=self.ctx.appliance, limit=limit)
        return {"appliance": self.ctx.appliance, "count": len(rows), "history": rows}

    def request_more_trials(self, target_trials: Optional[int] = None) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        if not p:
            raise RuntimeError("No initial prediction to expand")
        avail = int(p["max_trials_available"])
        cur = int(p["trials_used"])
        next_trials = min(avail, target_trials or min(avail, cur + 3))
        if next_trials <= cur:
            return {"expanded": False, "trials_used": cur, "max_trials_available": avail, "reason": "No additional trials left in block."}
        updated_pred = run_eeg_inference(
            file_path=self.ctx.eeg_file_path,
            appliance=self.ctx.appliance,
            model_name=self.ctx.model_name,
            settings=self.ctx.settings,
            block_index=self.ctx.block_index,
            max_trials=next_trials,
            min_trials=next_trials,
        )
        self.ctx.latest_prediction = updated_pred
        return {
            "expanded": True,
            "previous_trials": cur,
            "new_trials": updated_pred["trials_used"],
            "new_command": updated_pred["predicted_command"],
            "new_confidence": updated_pred["confidence"],
            "new_stability": updated_pred["stability_score"],
        }

    def evaluate_appliance_risk(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        if not p:
            raise RuntimeError("No EEG prediction to assess risk for")
        state = get_appliance_state(self.ctx.appliance)
        hist = get_command_history(self.ctx.appliance, limit=10)
        risk = assess_appliance_risk(
            appliance=self.ctx.appliance,
            command_code=p["predicted_command"],
            confidence=p["confidence"],
            stability_score=p["stability_score"],
            current_state=state["current_state"],
            command_history=hist,
            settings=self.ctx.settings,
        )
        self.ctx.latest_risk = risk
        return {
            "risk_level": risk.risk_level,
            "required_confidence": risk.required_confidence,
            "required_stability": risk.required_stability,
            "requires_confirmation": risk.requires_confirmation,
            "is_dummy_stimulus": risk.is_dummy_stimulus,
            "risk_score": risk.risk_score,
            "factors": risk.factors,
            "explanation": risk.explanation,
        }

    def validate_command(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        r = self.ctx.latest_risk
        if not p or not r:
            raise RuntimeError("Prediction and risk assessment must run before safety validation")
        safety = validate_command_safety(
            risk=r,
            confidence=p["confidence"],
            confidence_category=p["confidence_category"],
            stability_score=p["stability_score"],
            trials_used=p["trials_used"],
            max_trials_available=p["max_trials_available"],
            settings=self.ctx.settings,
            user_confirmed=self.ctx.user_confirmed,
        )
        self.ctx.latest_safety = safety
        return {
            "approved": safety.approved,
            "decision": safety.decision,
            "requires_confirmation": safety.requires_confirmation,
            "blocked_by_safety": safety.blocked_by_safety,
            "reason": safety.reason,
        }

    def request_user_confirmation(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        if not p:
            raise RuntimeError("No prediction for confirmation")
        set_appliance_indicator(
            self.ctx.appliance,
            "needs_confirmation",
            note=f"Awaiting confirmation for {p['predicted_command']}",
        )
        return {
            "confirmation_requested": True,
            "appliance": self.ctx.appliance,
            "command_code": p["predicted_command"],
            "confidence": p["confidence"],
            "message": f"Explicit confirmation requested for {p['predicted_command']} on {self.ctx.appliance}.",
        }

    def execute_simulated_command(self) -> Dict[str, Any]:
        p = self.ctx.latest_prediction
        s = self.ctx.latest_safety
        if not p or not s:
            raise RuntimeError("Safety validation must occur before simulated command execution")
        exec_res = execute_simulated_appliance_command(
            appliance=self.ctx.appliance,
            command_code=p["predicted_command"],
            safety_result=s,
            source="agent_orchestrator",
        )
        self.ctx.latest_execution = exec_res
        return exec_res

    def update_appliance_state(self, status_indicator: str, note: str = "") -> Dict[str, Any]:
        return set_appliance_indicator(self.ctx.appliance, status_indicator, note=note)

    def verify_simulated_result(self) -> Dict[str, Any]:
        state = get_appliance_state(self.ctx.appliance)
        ex = self.ctx.latest_execution
        if ex and ex.get("executed"):
            expected = ex["new_state"]
            verified = state["current_state"] == expected
            return {
                "verified": verified,
                "expected_state": expected,
                "observed_state": state["current_state"],
                "last_command": state["last_command"],
            }
        return {
            "verified": True,
            "expected_state": state["current_state"],
            "observed_state": state["current_state"],
            "note": "No state mutation performed (command was gated/rejected/held for confirmation).",
        }

    def record_agent_decision(self, decision: str, explanation: str) -> Dict[str, Any]:
        insert_row(
            "agent_memory",
            {
                "created_at": utc_now_iso(),
                "session_id": self.ctx.session_id,
                "appliance": self.ctx.appliance,
                "memory_type": "decision_record",
                "summary": f"{decision}: {explanation}",
                "payload_json": json.dumps({
                    "decision": decision,
                    "explanation": explanation,
                    "command": self.ctx.latest_prediction["predicted_command"] if self.ctx.latest_prediction else None,
                    "confidence": self.ctx.latest_prediction["confidence"] if self.ctx.latest_prediction else None,
                }),
            },
        )
        return {"recorded": True, "decision": decision}
