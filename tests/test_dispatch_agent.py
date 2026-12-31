"""The dispatch agent with a scripted fake model: no LLM or API key needed.

What matters here is the number of model calls: free API plans allow only a few per minute.
"""
from langchain_core.messages import AIMessage

from agents.assessment_agent import rule_based_assessment, _merge
from agents.dispatch_agent import MAX_ROUNDS, llm_dispatch
from simulation.baseline import baseline_dispatch
from simulation.events import set_unavailable
from simulation.validation import validate_plan
from tests.helpers import make_ambulances, make_graph, make_incidents

GOOD = {"INC-001": "AMB-001", "INC-002": "AMB-002", "INC-003": "AMB-003"}


class FakeModel:
    """Plays the scripted replies in order (the last one repeats) and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = replies, []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        reply = self.replies[min(len(self.seen), len(self.replies)) - 1]
        if isinstance(reply, str):
            return AIMessage(content=reply)
        return AIMessage(content="", tool_calls=[
            {"name": name, "args": args, "id": f"call-{len(self.seen)}-{k}"} for k, (name, args) in enumerate(reply)])


def assign(**pairs):
    return [("assign_all", {"assignments": [{"incident_id": i.replace("_", "-"), "ambulance_id": a}
                                            for i, a in pairs.items()]})]


def plan_of(plan):
    return {p["incident_id"]: p["ambulance_id"] for p in plan}


def run(monkeypatch, model, amb=None, **kw):
    monkeypatch.setattr("llm.get_llm", lambda: model)
    inc = _merge(make_incidents(), rule_based_assessment(make_incidents()))
    amb = make_ambulances() if amb is None else amb
    plan, note = llm_dispatch(make_graph(), amb, inc, [], **kw)
    return plan, note, amb, inc


def test_whole_plan_takes_one_model_call(monkeypatch):
    model = FakeModel(assign(**GOOD))
    plan, note, amb, inc = run(monkeypatch, model)
    assert len(model.seen) == 1
    assert plan_of(plan) == GOOD
    assert validate_plan(plan, amb, inc) == []
    assert "1 model rounds" in note


def test_first_message_already_holds_incidents_and_free_ambulances(monkeypatch):
    model = FakeModel(assign(**GOOD))
    amb = set_unavailable(make_ambulances(), "AMB-004")
    run(monkeypatch, model, amb)
    briefing = model.seen[0][-1].content
    assert all(i["id"] in briefing for i in make_incidents())
    assert all(a in briefing for a in ("AMB-001", "AMB-002", "AMB-003"))
    assert "AMB-004" not in briefing


def test_only_the_refused_assignment_is_asked_again(monkeypatch):
    twice = {**GOOD, "INC-002": "AMB-001"}                     # AMB-001 used twice: the second is refused
    model = FakeModel(assign(**twice), assign(**{"INC-002": "AMB-002"}))
    plan, _, amb, inc = run(monkeypatch, model)
    assert len(model.seen) == 2
    answer = model.seen[1][-1].content
    assert "AMB-001 is already assigned to INC-001" in answer
    assert "AMB-002" in answer                                 # the reply offers what is still free
    assert plan_of(plan) == GOOD


def test_stops_when_ambulances_run_out(monkeypatch):
    amb = make_ambulances()
    amb.loc[amb["ambulance_id"] != "AMB-001", "status"] = "unavailable"
    model = FakeModel(assign(**{"INC-001": "AMB-001"}))
    plan, *_ = run(monkeypatch, model, amb)
    assert len(model.seen) == 1
    assert plan_of(plan) == {"INC-001": "AMB-001"}


def test_replan_keeps_valid_assignments_and_only_fills_the_gap(monkeypatch):
    inc = _merge(make_incidents(), rule_based_assessment(make_incidents()))
    before = baseline_dispatch(make_graph(), make_ambulances(), inc)
    lost = before[0]
    amb = set_unavailable(make_ambulances(), lost["ambulance_id"])
    spare = next(a for a in amb.loc[amb["status"] == "available", "ambulance_id"]
                 if a not in plan_of(before).values())
    model = FakeModel(assign(**{lost["incident_id"]: spare}))
    plan, note, *_ = run(monkeypatch, model, amb, previous=before)
    assert len(model.seen) == 1
    assert "2 earlier assignments kept" in note
    assert plan_of(plan) == {**plan_of(before), lost["incident_id"]: spare}


def test_wrong_arguments_are_reported_to_the_model(monkeypatch):
    model = FakeModel([("assign_all", {"plan": "INC-001 AMB-001"})], assign(**GOOD))
    plan, *_ = run(monkeypatch, model)
    assert "wrong arguments" in model.seen[1][-1].content
    assert plan_of(plan) == GOOD


def test_a_model_that_never_finishes_is_stopped(monkeypatch):
    model = FakeModel(assign(**{"INC-001": "AMB-001"}))        # repeats the same call forever
    plan, *_ = run(monkeypatch, model)
    assert len(model.seen) == MAX_ROUNDS
    assert plan_of(plan) == {"INC-001": "AMB-001"}             # incomplete: the validator will reject it
