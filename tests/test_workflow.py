"""Runs the LangGraph pipeline without any LLM or API key (offline mode and fake agents)."""
from tests.helpers import make_graph, make_ambulances, make_incidents, road, nid
from simulation.events import close_road_on_route
from simulation.validation import validate_plan


def _run(incidents, closed, amb):
    from graph.workflow import run_pipeline
    return run_pipeline(make_graph(), amb, incidents, closed, use_llm=False)


def test_pipeline_approves_and_covers_all():
    out = _run(make_incidents(), [], make_ambulances())
    assert out["approved"] is True
    assert len(out["assignments"]) == 3
    assert out["escalations"] == []
    assert out["incidents"][0]["priority"] == 1


def test_pipeline_escalates_unreachable_incident():
    G = make_graph()
    closed = [road(G, nid(1, 2), nid(2, 2)), road(G, nid(3, 2), nid(2, 2)),
              road(G, nid(2, 1), nid(2, 2)), road(G, nid(2, 3), nid(2, 2))]
    out = _run(make_incidents(), closed, make_ambulances())
    assert out["approved"] is True
    assert out["escalations"] == ["INC-001"]
    assert len(out["assignments"]) == 2


def test_pipeline_resource_shortage():
    amb = make_ambulances()
    amb.loc[amb["ambulance_id"] != "AMB-001", "status"] = "unavailable"
    out = _run(make_incidents(), [], amb)
    assert out["approved"] is True
    assert [p["incident_id"] for p in out["assignments"]] == ["INC-001"]


def test_pipeline_replans_after_new_closure():
    G, amb = make_graph(), make_ambulances()
    first = _run(make_incidents(), [], amb)
    closed = [close_road_on_route(G, first["assignments"][0]["route"], group="event-1")]
    second = _run(first["incidents"], closed, amb)          # already assessed: reused
    assert second["assessment_source"] == "cached"
    assert second["approved"] is True
    assert validate_plan(second["assignments"], amb, second["incidents"], closed) == []


# ---- retry loop and fallback, using fake agents so no LLM or API key is needed ----
def _fake_critique(plan, errors, escalations, metrics, baseline, use_llm=True):
    return {"summary": "fake critic", "issues": list(errors), "suggestions": ["fix it"]}


def _run_with_fake_dispatch(fake_dispatch, closed=()):
    import graph.workflow as wf
    from graph.workflow import run_pipeline
    from agents.assessment_agent import rule_based_assessment, _merge
    inc = make_incidents()
    inc = _merge(inc, rule_based_assessment(inc))             # pre-assessed: no LLM call
    old_d, old_c = wf.llm_dispatch, wf.critique
    wf.llm_dispatch, wf.critique = fake_dispatch, _fake_critique
    try:
        return run_pipeline(make_graph(), make_ambulances(), inc, list(closed), use_llm=True)
    finally:
        wf.llm_dispatch, wf.critique = old_d, old_c


def test_retry_loop_fixes_a_bad_first_plan():
    from simulation.baseline import baseline_dispatch

    def fake(G_, amb_, incidents, closed, feedback="", unreachable_ids=(), **kw):
        plan = baseline_dispatch(G_, amb_, incidents, closed)
        if not feedback:                                      
            plan = [dict(p) for p in plan]
            plan[1]["ambulance_id"] = plan[0]["ambulance_id"]
        return plan, "fake agent"

    out = _run_with_fake_dispatch(fake)
    assert out["approved"] is True
    assert out["iteration"] == 2                               
    assert out["used_fallback"] is False


def test_fallback_after_repeated_bad_plans():
    from simulation.baseline import baseline_dispatch

    def always_bad(G_, amb_, incidents, closed, feedback="", unreachable_ids=(), **kw):
        plan = [dict(p) for p in baseline_dispatch(G_, amb_, incidents, closed)]
        plan[1]["ambulance_id"] = plan[0]["ambulance_id"]
        return plan, "fake bad agent"

    out = _run_with_fake_dispatch(always_bad)
    assert out["used_fallback"] is True
    assert out["approved"] is True                             
    assert any("[Fallback]" in line for line in out["log"])


def test_close_road_prefers_a_piece_with_a_detour():
    from simulation.baseline import baseline_dispatch
    from simulation.routing import route
    G, amb = make_graph(), make_ambulances()
    inc = make_incidents()
    plan = baseline_dispatch(G, amb, inc)
    road_piece = close_road_on_route(G, plan[0]["route"], closed_roads=[])
    path = plan[0]["route"]["path"]
    assert route(G, path[0], path[-1], [road_piece]) is not None






def test_seed_from_previous_keeps_only_valid_assignments():
    from agents.dispatch_agent import seed_from_previous
    from simulation.baseline import baseline_dispatch
    from agents.assessment_agent import rule_based_assessment, _merge
    from simulation.events import set_unavailable
    G, amb = make_graph(), make_ambulances()
    inc = _merge(make_incidents(), rule_based_assessment(make_incidents()))
    plan = baseline_dispatch(G, amb, inc)
    amb2 = set_unavailable(amb, plan[0]["ambulance_id"])
    free = amb2[amb2["status"] == "available"].set_index("ambulance_id")
    kept, used = seed_from_previous(G, free, {i["id"]: i for i in inc}, [], plan)
    assert plan[0]["incident_id"] not in kept                      
    assert len(kept) == len(plan) - 1 and len(used) == len(kept)


def test_pipeline_replan_with_previous_changes_only_what_is_needed():
    from simulation.events import set_unavailable, diff_plans
    from graph.workflow import run_pipeline
    G, amb = make_graph(), make_ambulances()
    first = _run(make_incidents(), [], amb)
    amb2 = set_unavailable(amb, first["assignments"][0]["ambulance_id"])
    second = run_pipeline(G, amb2, first["incidents"], [], use_llm=False, previous=first["assignments"])
    assert second["approved"] is True
    changes = diff_plans(first["assignments"], second["assignments"])
    assert [c["incident"] for c in changes] == [first["assignments"][0]["incident_id"]]



def test_pipeline_is_approved_when_some_ambulances_are_cut_off():
    G = make_graph()
    closed = [road(G, nid(0, 3), nid(0, 4)), road(G, nid(1, 4), nid(0, 4)),
              road(G, nid(3, 4), nid(4, 4)), road(G, nid(4, 3), nid(4, 4))]
    out = _run(make_incidents(), closed, make_ambulances())
    assert out["approved"] is True
    assert len(out["assignments"]) == 2


def test_crashed_dispatch_agent_counts_as_fallback():
    def crash(*args, **kw):
        raise TimeoutError("no answer from the model")

    out = _run_with_fake_dispatch(crash)
    assert out["approved"] is True and len(out["assignments"]) == 3
    assert out["used_fallback"] is True
    assert out["dispatch_failures"] == 1
    assert "TimeoutError" in out["fallback_reason"] and out["fallback_reason"] in out["report"]


def test_crash_then_valid_llm_plan_is_not_a_fallback():
    """Crash, rejected plan, then a good LLM plan: the final plan is the LLM's, but the crash stays counted."""
    from simulation.baseline import baseline_dispatch
    import graph.workflow as wf
    calls = []

    def flaky(G_, amb_, incidents, closed, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("no answer from the model")
        return baseline_dispatch(G_, amb_, incidents, closed), "fake agent"

    real = wf.validate_plan
    wf.validate_plan = lambda *a, **kw: ["forced error"] if len(calls) == 1 else real(*a, **kw)
    try:
        out = _run_with_fake_dispatch(flaky)
    finally:
        wf.validate_plan = real
    assert out["approved"] is True and out["iteration"] == 2
    assert out["used_fallback"] is False and out["fallback_reason"] == ""
    assert out["dispatch_failures"] == 1


def test_offline_mode_is_not_a_fallback():
    out = _run(make_incidents(), [], make_ambulances())
    assert out["used_fallback"] is False and out["dispatch_failures"] == 0


def test_evaluation_counts_crashed_agents():
    import graph.workflow as wf
    from scripts.evaluate import run_evaluation, summarise

    def crash(*args, **kw):
        raise TimeoutError("no answer from the model")

    old_d, old_c = wf.llm_dispatch, wf.critique
    wf.llm_dispatch, wf.critique = crash, _fake_critique
    try:
        rows = run_evaluation(make_graph(), make_ambulances(), (31.602, -7.998), use_llm=True, magnitudes=(6.5,))
    finally:
        wf.llm_dispatch, wf.critique = old_d, old_c
    _, summary = summarise(rows)
    assert (summary["fallback_%"] == 100).all() and (summary["replan_fallback_%"] == 100).all()
    assert summary["dispatch_failures"].sum() == 2 * len(rows)            # first plan and replan


def test_fallback_is_approved_when_some_ambulances_are_cut_off():
    from simulation.baseline import baseline_dispatch
    G = make_graph()
    closed = [road(G, nid(0, 3), nid(0, 4)), road(G, nid(1, 4), nid(0, 4)),
              road(G, nid(3, 4), nid(4, 4)), road(G, nid(4, 3), nid(4, 4))]

    def always_bad(G_, amb_, incidents, closed_, **kw):
        plan = [dict(p) for p in baseline_dispatch(G_, amb_, incidents, closed_)]
        plan[1]["ambulance_id"] = plan[0]["ambulance_id"]
        return plan, "fake bad agent"

    out = _run_with_fake_dispatch(always_bad, closed)
    assert out["used_fallback"] is True
    assert out["validation_errors"] == [] and out["approved"] is True
    assert len(out["assignments"]) == 2


def test_fallback_after_empty_plans_is_approved_when_some_ambulances_are_cut_off():
    def always_empty(G_, amb_, incidents, closed, feedback="", unreachable_ids=(), **kw):
        return [], "fake empty agent"

    G = make_graph()
    closed = [road(G, nid(0, 3), nid(0, 4)), road(G, nid(1, 4), nid(0, 4)),
              road(G, nid(3, 4), nid(4, 4)), road(G, nid(4, 3), nid(4, 4))]
    out = _run_with_fake_dispatch(always_empty, closed)
    assert out["used_fallback"] is True
    assert len(out["assignments"]) == 2                        # the most that can be covered here
    assert out["validation_errors"] == []
    assert out["approved"] is True
