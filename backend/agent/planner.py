"""C. Agent Planner with optional local/compatible LLM narration and transparent rule-based fallback."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
import httpx

from backend.config import RuntimeSettings


def create_initial_plan(perception: Dict[str, Any], context: Dict[str, Any]) -> List[Dict[str, str]]:
    plan: List[Dict[str, str]] = [
        {"step": "1", "action": "evaluate_appliance_risk", "rationale": "Assess appliance-specific risk policy and command context."},
        {"step": "2", "action": "validate_command", "rationale": "Run independent deterministic safety validator (cannot be bypassed)."},
    ]

    conf_cat = perception["confidence_category"]
    trials_used = perception["trials_used"]
    max_avail = perception["max_trials_available"]

    if conf_cat == "MEDIUM" and trials_used < max_avail:
        plan.insert(0, {
            "step": "0",
            "action": "request_more_trials",
            "rationale": f"Medium confidence ({perception['confidence']:.2%}); gather additional EEG trials ({trials_used}/{max_avail} used).",
        })

    if context.get("risk_level") == "HIGH" and not context.get("user_confirmed"):
        plan.append({
            "step": "3",
            "action": "request_user_confirmation_if_needed",
            "rationale": "High-risk appliance requires explicit user confirmation before simulated execution.",
        })
    else:
        plan.append({
            "step": "3",
            "action": "execute_if_safety_approved",
            "rationale": "Execute simulated appliance command only if safety validator approves.",
        })
    plan.append({"step": "4", "action": "verify_and_reflect", "rationale": "Verify simulated state and record reflection in SQLite memory."})
    return plan


def generate_explanation(
    perception: Dict[str, Any],
    risk: Dict[str, Any],
    safety: Dict[str, Any],
    execution: Optional[Dict[str, Any]],
    settings: RuntimeSettings,
) -> tuple[str, str]:
    """
    Returns (mode, explanation).
    Offline rule-based fallback is always guaranteed and clearly labeled 'rule_based_fallback'.
    """
    rule_summary = (
        f"Recognized '{perception['predicted_command']}' ({perception['confidence']:.1%} confidence, "
        f"{perception['trials_used']} trial groups, stability {perception['stability_score']:.0%}). "
        f"Risk engine rated {perception['appliance']} as {risk['risk_level']} risk. "
        f"Safety decision: {safety['decision']} — {safety['reason']}"
    )

    if not settings.llm_enabled or settings.llm_provider == "none":
        return "rule_based_fallback", rule_summary

    prompt = (
        "You are NeuroHome's explanation assistant. Summarize this EEG smart-home control decision in 2 clear sentences "
        "for a non-technical user without altering or contradicting the safety decision.\n"
        f"Appliance: {perception['appliance']}, Command: {perception['predicted_command']}, "
        f"Confidence: {perception['confidence']:.2%}, Risk: {risk['risk_level']}, "
        f"Safety Decision: {safety['decision']}, Reason: {safety['reason']}, "
        f"Executed: {bool(execution and execution.get('executed'))}."
    )

    try:
        if settings.llm_provider == "ollama":
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    f"{settings.llm_base_url.rstrip('/')}/api/generate",
                    json={"model": settings.llm_model, "prompt": prompt, "stream": False},
                )
                if r.status_code == 200 and r.json().get("response"):
                    return "llm_assisted", r.json()["response"].strip()
        elif settings.llm_provider == "openai_compatible":
            api_key = os.getenv("LLM_API_KEY", "")
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    f"{settings.llm_base_url.rstrip('/')}/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": settings.llm_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 140,
                    },
                )
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"].strip()
                    if text:
                        return "llm_assisted", text
    except Exception:
        pass

    return "rule_based_fallback", rule_summary
