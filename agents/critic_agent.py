import json

PROMPT = """You are the Critic Agent in an educational earthquake-response SIMULATION (fictional data).
A deterministic validator has already checked the plan; never contradict its errors.

Validator errors: {errors}
Incidents nobody can reach (escalate to human coordinators): {escalations}
Plan metrics: {metrics}
Baseline solver metrics (reference): {baseline}
Plan: {plan}

Write: summary (2 short sentences), issues (list; empty if the plan is clean), suggestions
(concrete corrections, for example which ambulance to swap). Keep it factual and brief."""


def _plain(plan):
    return [{"incident": p["incident_id"], "ambulance": p["ambulance_id"],
             "from": p["from"], "minutes": p["minutes"]} for p in plan]


def critique(plan, errors, escalations, metrics, baseline_metrics, use_llm=True):
    """Explains the validation result. Approval itself is decided by code, never by this text."""
    template = {
        "summary": ("Plan passed all hard checks." if not errors
                    else f"Plan rejected: {len(errors)} validation error(s)."),
        "issues": list(errors),
        "suggestions": (["Fix the listed errors and re-plan."] if errors else []),
    }
    if not use_llm:
        return template
    try:
        from llm import get_llm
        from simulation.schemas import Critique
        res = get_llm().with_structured_output(Critique).invoke(PROMPT.format(
            errors=errors or "none", escalations=escalations or "none",
            metrics=metrics, baseline=baseline_metrics,
            plan=json.dumps(_plain(plan))))
        return {"summary": res.summary, "issues": res.issues, "suggestions": res.suggestions}
    except Exception as e:
        print(f"[critic] LLM unavailable ({type(e).__name__}); using template")
        return template