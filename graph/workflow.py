from langgraph.graph import StateGraph, START, END

from graph.state import DisasterState
from simulation.baseline import baseline_dispatch, plan_metrics
from simulation.reasons import explain_plan
from simulation.routing import nearest_ambulances
from simulation.validation import validate_plan, coverage_info
from agents.assessment_agent import assess_incidents
from agents.dispatch_agent import llm_dispatch
from agents.critic_agent import critique

MAX_RETRIES = 3
EFFICIENCY_TOLERANCE = 1.10      

def find_unreachable(G, ambulances, incidents, closed_roads):
    return [i["id"] for i in incidents
            if not nearest_ambulances(G, ambulances, i["node"], closed_roads, k=1)]


def build_graph(G, ambulances, use_llm=True, max_retries=MAX_RETRIES):
    """assess -> dispatch -> validate -> critic -> (retry dispatch | fallback | report)."""

    def assess(state):
        incs, src = assess_incidents(state["incidents"], G, ambulances,
                                     state["closed_roads"], use_llm=use_llm)
        return {"incidents": incs, "assessment_source": src, "iteration": 0,
                "approved": False, "inefficient": False, "critic_feedback": {},
                "used_fallback": False, "fallback_reason": "", "dispatch_failures": 0,
                "log": [f"[Assessment] {len(incs)} incidents ({src}); order: "
                        f"{[i['id'] for i in incs]}"]}

    def dispatch(state):
        it = state.get("iteration", 0)
        unreachable = find_unreachable(G, ambulances, state["incidents"], state["closed_roads"])
        fb = state.get("critic_feedback") or {}
        parts = (fb.get("errors", [])
                 + ([fb["efficiency_note"]] if fb.get("efficiency_note") else [])
                 + fb.get("suggestions", []))
        feedback = "\n".join(parts) if it > 0 else ""

        plan, note = None, "baseline solver (offline mode)"
        reason, failures = "", state.get("dispatch_failures", 0)
        if use_llm:
            try:
                plan, note = llm_dispatch(G, ambulances, state["incidents"], state["closed_roads"],
                                          feedback=feedback, unreachable_ids=unreachable,
                                          previous=state.get("previous_assignments"))
            except Exception as e:
                note = f"LLM dispatch failed ({type(e).__name__}); using baseline solver"
                reason = f"The LLM dispatch agent failed ({type(e).__name__}); the baseline solver plan was used."
                failures += 1
        if plan is None:
            plan = baseline_dispatch(G, ambulances, state["incidents"], state["closed_roads"],
                                     previous=state.get("previous_assignments"))
        return {"assignments": plan, "unreachable_ids": unreachable,
                "used_fallback": bool(reason), "fallback_reason": reason, "dispatch_failures": failures,
                "log": [f"[Dispatch] attempt {it + 1}: {len(plan)} assignments via {note}"]}

    def validate(state):
        errs = validate_plan(state["assignments"], ambulances, state["incidents"],
                             state["closed_roads"], unreachable_ids=state["unreachable_ids"], coverage=coverage_info(G, ambulances, state["incidents"], state["closed_roads"]))
        return {"validation_errors": errs,
                "log": [f"[Validator] {len(errs)} error(s): {errs}" if errs
                        else "[Validator] 0 errors"]}

    def critic(state):
        errs = state["validation_errors"]
        incidents = state["incidents"]
        metrics = plan_metrics(state["assignments"], incidents)
        base, extra, inefficient = metrics, [], False

        if use_llm:
            base_plan = baseline_dispatch(G, ambulances, incidents, state["closed_roads"],
                                          previous=state.get("previous_assignments"))
            base = plan_metrics(base_plan, incidents)
            if (not errs and base["weighted_cost"] > 0
                    and metrics["weighted_cost"] > EFFICIENCY_TOLERANCE * base["weighted_cost"]):
                inefficient = True
                cur = {p["incident_id"]: p for p in state["assignments"]}
                for b in base_plan:
                    p = cur.get(b["incident_id"])
                    if p and p["minutes"] - b["minutes"] >= 0.5:
                        extra.append(f"{b['incident_id']}: {b['ambulance_id']} ({b['minutes']} min) "
                                     f"is faster than {p['ambulance_id']} ({p['minutes']} min)")

        c = critique(state["assignments"], errs, state["unreachable_ids"],
                     metrics, base, use_llm=use_llm)
        it = state.get("iteration", 0) + 1
        approved = not errs and not (inefficient and it < max_retries)
        note = (f"The plan is valid but costs {metrics['weighted_cost']} against "
                f"{base['weighted_cost']} for the reference solver." if inefficient else "")
        label = "APPROVED" if approved else ("REJECTED (inefficient)" if not errs else "REJECTED")
        return {"approved": approved, "inefficient": inefficient, "iteration": it,
                "metrics": metrics, "baseline_metrics": base,
                "critic_feedback": {"errors": errs, "issues": c["issues"],
                                    "suggestions": c["suggestions"] + extra,
                                    "summary": c["summary"], "efficiency_note": note},
                "log": [f"[Critic] {label} (attempt {it}/{max_retries}): {c['summary']}"]
                       + ([f"[Critic] hints: {extra}"] if extra else [])}

    def decide(state):
        if state["approved"]:
            return "report"
        if state["iteration"] >= max_retries:
            return "fallback" if use_llm else "report"
        return "dispatch"

    def fallback(state):
        plan = baseline_dispatch(G, ambulances, state["incidents"], state["closed_roads"],
                                 previous=state.get("previous_assignments"))
        errs = validate_plan(plan, ambulances, state["incidents"], state["closed_roads"],
                             unreachable_ids=state["unreachable_ids"],
                             coverage=coverage_info(G, ambulances, state["incidents"], state["closed_roads"]))
        return {"assignments": plan, "validation_errors": errs, "approved": not errs,
                "used_fallback": True,
                "fallback_reason": "The LLM plan failed validation; the baseline solver plan was used.",
                "metrics": plan_metrics(plan, state["incidents"]),
                "log": [f"[Fallback] LLM plan still invalid after {max_retries} attempts; "
                        f"using the baseline solver ({'valid' if not errs else 'STILL INVALID: ' + str(errs)})"]}

    def report(state):
        covered = {a["incident_id"] for a in state["assignments"]}
        unreachable = state.get("unreachable_ids", [])
        short = [i["id"] for i in state["incidents"]
                 if i["id"] not in covered and i["id"] not in unreachable]
        status = "APPROVED" if state["approved"] else "NOT APPROVED (unresolved issues)"
        lines = [f"Status: {status}",
                 f"Covered: {len(covered)} of {len(state['incidents'])} incidents"]
        if unreachable:
            lines.append(f"ESCALATE to human coordinators, no ambulance can reach: {unreachable}")
        if short:
            lines.append(f"Not covered because ambulances ran out: {short}")
        if state.get("used_fallback"):
            lines.append(state["fallback_reason"])
        elif state.get("inefficient") and state["approved"]:
            lines.append("Note: the plan is valid but slower than the reference solver.")
        text = "\n".join(lines)
        return {"escalations": unreachable, "report": text, "log": [f"[Report] {lines[0]}; {lines[1]}"]}

    g = StateGraph(DisasterState)
    for name, fn in [("assess", assess), ("dispatch", dispatch), ("validate", validate),
                     ("critic", critic), ("fallback", fallback), ("report", report)]:
        g.add_node(name, fn)
    g.add_edge(START, "assess")
    g.add_edge("assess", "dispatch")
    g.add_edge("dispatch", "validate")
    g.add_edge("validate", "critic")
    g.add_conditional_edges("critic", decide,
                            {"dispatch": "dispatch", "fallback": "fallback", "report": "report"})
    g.add_edge("fallback", "report")
    g.add_edge("report", END)
    return g.compile()


def run_pipeline(G, ambulances, incidents, closed_roads, use_llm=True, previous=None):
    """previous = the plan already dispatched (when replanning): unaffected assignments are kept."""
    app = build_graph(G, ambulances, use_llm=use_llm)
    out = app.invoke({"incidents": incidents, "closed_roads": closed_roads,
                      "previous_assignments": previous or [], "log": [], "iteration": 0})
    out["reasons"] = explain_plan(G, ambulances, out["incidents"], closed_roads, out["assignments"], previous)
    return out