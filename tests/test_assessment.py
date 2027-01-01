"""Priorities: the LLM judges the severity, code does the sorting. A fake model answers, so no API key is needed."""
from types import SimpleNamespace

from agents.assessment_agent import assess_incidents
from tests.helpers import make_ambulances, make_graph, nid


def incident(iid, damage, people, node=nid(2, 2)):
    return {"id": iid, "node": node, "lat": 31.6, "lon": -8.0, "raw_damage": damage, "people_affected": people,
            "report": "Structural collapse"}


def order(incidents, monkeypatch=None, severity=None):
    """Ids from most to least urgent. severity: {id: level} answered by the fake LLM; None = offline rules."""
    if severity:
        from simulation.schemas import AssessedIncident, Assessment
        answer = Assessment(incidents=[AssessedIncident(id=i, severity=s, rationale="fake")
                                       for i, s in severity.items()])
        monkeypatch.setattr("llm.get_structured_llm", lambda schema: SimpleNamespace(invoke=lambda prompt: answer))
    out, source = assess_incidents(incidents, make_graph(), make_ambulances(), [], use_llm=bool(severity))
    assert source == ("llm" if severity else "rules")
    assert [i["priority"] for i in out] == list(range(1, len(out) + 1))
    return [i["id"] for i in out]


# the case seen in the app: both are high, the one with fewer people has slightly more damage
SEEN = [incident("INC-002", 0.57, 5), incident("INC-003", 0.55, 10)]


def test_more_people_come_first_when_severity_is_equal(monkeypatch):
    assert order(SEEN, monkeypatch, {"INC-002": "high", "INC-003": "high"}) == ["INC-003", "INC-002"]


def test_offline_rules_use_the_same_order():
    assert order(SEEN) == ["INC-003", "INC-002"]


def test_severity_chosen_by_the_llm_comes_before_the_number_of_people(monkeypatch):
    incidents = [incident("INC-001", 0.45, 20), incident("INC-002", 0.40, 2)]
    assert order(incidents, monkeypatch, {"INC-001": "medium", "INC-002": "high"}) == ["INC-002", "INC-001"]


def test_ties_are_broken_by_damage_then_by_id(monkeypatch):
    incidents = [incident("INC-003", 0.6, 8), incident("INC-001", 0.6, 8), incident("INC-002", 0.7, 8)]
    assert order(incidents, monkeypatch, {i["id"]: "high" for i in incidents}) == ["INC-002", "INC-001", "INC-003"]


def test_the_only_ambulance_goes_where_more_people_are():
    from graph.workflow import run_pipeline
    amb = make_ambulances()
    amb.loc[amb["ambulance_id"] != "AMB-001", "status"] = "unavailable"
    incidents = [incident("INC-002", 0.57, 5, nid(0, 1)), incident("INC-003", 0.55, 10, nid(4, 0))]
    out = run_pipeline(make_graph(), amb, incidents, [], use_llm=False)
    assert out["approved"] is True
    assert [p["incident_id"] for p in out["assignments"]] == ["INC-003"]
