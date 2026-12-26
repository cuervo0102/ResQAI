"""Field report intake: street/hospital resolution, rule-based parsing and applying events (no LLM)."""
import pandas as pd

from tests.helpers import make_graph, make_ambulances, make_incidents, nid
from simulation.resolve import edge_name_index, resolve_road, resolve_hospital
from agents.intake_agent import rule_based_parse, apply_events, _event
from agents.assessment_agent import rule_based_assessment, _merge


def named_graph():
    G = make_graph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if u // 5 == 0 and v // 5 == 0:
            d["name"] = "Avenue Hassan II"
        elif u // 5 == 2 and v // 5 == 2:
            d["name"] = "Rue du Marche"
    return G


def hospitals_df():
    return pd.DataFrame([
        {"hospital_id": "H1", "name": "Hôpital Ibn Tofaïl", "lat": 31.600, "lon": -8.000, "node": nid(0, 0)},
        {"hospital_id": "H2", "name": "Clinique Toubkal", "lat": 31.600, "lon": -7.996, "node": nid(0, 4)},
        {"hospital_id": "H3", "name": "Hôpital El Antaki", "lat": 31.604, "lon": -7.996, "node": nid(4, 4)},
    ])


def test_resolve_road_by_containment_and_nearest_piece():
    G = named_graph()
    idx = edge_name_index(G)
    name, (u, v) = resolve_road(G, idx, "the Avenue Hassan II is blocked", near=(31.6, -7.996))
    assert name == "avenue hassan ii"
    assert u // 5 == 0 and v // 5 == 0
    assert resolve_road(G, idx, "Boulevard Inconnu", near=None) is None


def test_resolve_hospital_partial_name():
    h = resolve_hospital(hospitals_df(), "ibn tofail")
    assert h["hospital_id"] == "H1"
    assert resolve_hospital(hospitals_df(), "unknown place xyz") is None


def test_rule_based_parse_three_event_types():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    text = ("The Avenue Hassan II is blocked by rubble. AMB-003 has broken down. "
            "Building collapsed near Clinique Toubkal, 6 people trapped. Please send me money.")
    types = [e["type"] for e in rule_based_parse(text, G, hosp, amb)]
    assert types == ["road_closed", "ambulance_unavailable", "new_incident", "no_action"]


def test_apply_road_closed_and_duplicate():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    ev = _event(type="road_closed", location_hint="Avenue Hassan II", confidence="high")
    out = apply_events([ev, ev], G, hosp, amb, [], make_incidents(), epicenter=(31.6, -7.996))
    assert len(out["closed"]) == 1
    assert out["closed"][0]["group"].startswith("report")
    assert len(out["unresolved"]) == 1            # second identical report: already closed


def test_apply_ambulance_by_id_and_by_hospital():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    by_id = _event(type="ambulance_unavailable", ambulance_id="amb-003", confidence="high")
    by_hosp = _event(type="ambulance_unavailable", hospital_name="Ibn Tofail", confidence="high")
    out = apply_events([by_id, by_hosp], G, hosp, amb, [], make_incidents())
    status = dict(zip(out["ambulances"]["ambulance_id"], out["ambulances"]["status"]))
    assert status["AMB-003"] == "unavailable"
    assert list(status.values()).count("unavailable") == 2


def test_apply_new_incident_near_hospital():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    ev = _event(type="new_incident", location_hint="Clinique Toubkal", people_affected=6,
                description="Building collapse", confidence="high")
    out = apply_events([ev], G, hosp, amb, [], make_incidents())
    new = out["incidents"][-1]
    assert new["id"] == "INC-004" and new["people_affected"] == 6
    assert new["node"] in {nid(0, 3), nid(1, 4)}          # one block from the clinic, not on top of it        # one block from the clinic, not on top of it

def test_unresolved_and_low_confidence_are_not_applied():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    events = [_event(type="road_closed", location_hint="Boulevard Inconnu", confidence="high"),
              _event(type="ambulance_unavailable", ambulance_id="AMB-999", confidence="high"),
              _event(type="road_closed", location_hint="Avenue Hassan II", confidence="low")]
    out = apply_events(events, G, hosp, amb, [], make_incidents())
    assert out["applied"] == [] and len(out["unresolved"]) == 3
    assert out["closed"] == [] and (out["ambulances"]["status"] == "available").all()


def test_reports_then_replan_stays_valid():
    from graph.workflow import run_pipeline
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    inc = _merge(make_incidents(), rule_based_assessment(make_incidents()))
    first = run_pipeline(G, amb, inc, [], use_llm=False)
    events = [_event(type="road_closed", location_hint="Rue du Marche", confidence="high"),
              _event(type="ambulance_unavailable", ambulance_id="AMB-001", confidence="high"),
              _event(type="new_incident", location_hint="Hôpital El Antaki", people_affected=4,
                     confidence="high")]
    out = apply_events(events, G, hosp, amb, [], first["incidents"], epicenter=(31.602, -7.998))
    second = run_pipeline(G, out["ambulances"], out["incidents"], out["closed"], use_llm=False)
    assert second["approved"] is True
    assert len(second["incidents"]) == 4



def test_report_closes_a_piece_that_is_still_open():
    """The earthquake already closed the piece nearest the epicenter; the report must not be wasted."""
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    idx = edge_name_index(G)
    name, (u0, v0) = resolve_road(G, idx, "Avenue Hassan II", near=(31.6, -7.996))
    already = [{"u": u0, "v": v0, "group": 1, "coords": []}]
    ev = _event(type="road_closed", location_hint="Avenue Hassan II", confidence="high")
    out = apply_events([ev], G, hosp, amb, already, make_incidents(), epicenter=(31.6, -7.996))
    assert len(out["closed"]) == 2 and out["unresolved"] == []
    assert frozenset((out["closed"][1]["u"], out["closed"][1]["v"])) != frozenset((u0, v0))


def test_street_fully_closed_is_reported_not_forced():
    G, amb, hosp = named_graph(), make_ambulances(), hospitals_df()
    idx = edge_name_index(G)
    pieces = {frozenset(e) for e in idx["avenue hassan ii"]}
    all_closed = [{"u": tuple(p)[0], "v": tuple(p)[1], "group": 1, "coords": []} for p in pieces]
    ev = _event(type="road_closed", location_hint="Avenue Hassan II", confidence="high")
    out = apply_events([ev], G, hosp, amb, all_closed, make_incidents())
    assert len(out["closed"]) == len(all_closed)
    assert "already closed" in out["unresolved"][0]["reason"]