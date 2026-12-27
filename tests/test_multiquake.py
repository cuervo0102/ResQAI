"""Scenario 2: overlapping signals are separated, and each earthquake is processed on its own (no LLM)."""
import copy

import numpy as np
import pytest

from multiquake.detection import detect_events
from multiquake.session import MultiQuakeSession
from multiquake.signals import record
from simulation.earthquake import generate_event, haversine_km
from simulation.validation import coverage_info, validate_plan
from tests.helpers import make_ambulances, make_graph

NORTH = {"lat": 31.655, "lon": -8.010, "magnitude": 6.5, "time": 2.0}
SOUTH = {"lat": 31.602, "lon": -7.998, "magnitude": 5.6, "time": 6.0}


def km(a, b):
    return haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])


def make_session(n_ambulances=30):
    import pandas as pd
    amb = pd.concat([make_ambulances()] * 8, ignore_index=True).head(n_ambulances)
    amb["ambulance_id"] = [f"AMB-{k + 1:03d}" for k in range(len(amb))]
    near = {**SOUTH, "lat": 31.6025, "lon": -7.9985}
    first = {**NORTH, "lat": 31.6010, "lon": -7.9970, "magnitude": 6.0}
    return MultiQuakeSession(make_graph(), amb, [first, near])


def check_no_conflict(s):
    used = [p["ambulance_id"] for ev in s.events.values() for p in ev.result["assignments"]]
    assert len(used) == len(set(used))
    for eid, ev in s.events.items():
        amb = s.ambulances_for(eid)
        cov = coverage_info(s.G, amb, ev.incidents, s.all_closed())
        assert validate_plan(ev.result["assignments"], amb, ev.incidents, s.all_closed(),
                             unreachable_ids=ev.result["escalations"], coverage=cov) == []


def test_single_earthquake_is_never_split_in_two():
    assert len(detect_events(record([NORTH]))["events"]) == 1


def test_noise_alone_is_not_an_earthquake():
    rec = record([NORTH])
    rec["traces"] = np.random.default_rng(1).normal(0, 0.02, rec["traces"].shape)
    assert detect_events(rec)["events"] == []


@pytest.mark.parametrize("delay", [4, 6, 15])
def test_overlapping_earthquakes_are_separated(delay):
    sources = [NORTH, {**SOUTH, "time": 2.0 + delay}]
    found = detect_events(record(sources))
    assert len(found["events"]) == 2
    for true, seen in zip(sources, found["events"]):
        assert km(true, seen) < 0.5
        assert abs(true["magnitude"] - seen["magnitude"]) <= 0.2
        assert abs(true["time"] - seen["time"]) < 0.2


def test_signals_really_overlap_and_no_wave_belongs_to_both():
    found = detect_events(record([NORTH, SOUTH]))
    times = [[p["time"] for p in found["picks"] if p["event"] == e] for e in (0, 1)]
    assert min(times[1]) < max(times[0])                 # B's first wave arrives before A's last one
    for e in (0, 1):
        slots = [(p["station"], p["phase"]) for p in found["picks"] if p["event"] == e]
        assert len(slots) == len(set(slots)) >= 9


def test_same_place_twice_is_still_two_earthquakes():
    assert len(detect_events(record([NORTH, {**NORTH, "time": 8.0}]))["events"]) == 2


def test_events_keep_their_own_data():
    s = make_session()
    a, b = s.events["A"], s.events["B"]
    assert {i["event_id"] for i in a.incidents} == {"A"} and {i["event_id"] for i in b.incidents} == {"B"}
    assert not {i["id"] for i in a.incidents} & {i["id"] for i in b.incidents}
    before = copy.deepcopy((b.detection, b.picks, b.incidents, b.closed, b.status, b.result, b.log))
    s.dispatch("A")
    assert a.status == "dispatched"
    assert (b.detection, b.picks, b.incidents, b.closed, b.status, b.result, b.log) == before


def test_both_plans_are_valid_and_never_share_an_ambulance():
    s = make_session()
    s.dispatch_all()
    assert all(ev.result["approved"] for ev in s.events.values())
    check_no_conflict(s)


def test_shortage_still_gives_no_conflict():
    s = make_session(n_ambulances=6)
    s.dispatch_all()
    check_no_conflict(s)


def test_losing_an_ambulance_replans_only_its_own_earthquake():
    s = make_session()
    s.dispatch_all()
    a_before = s.events["A"].result
    unit = s.events["B"].result["assignments"][0]["ambulance_id"]
    assert s.take_out(unit) == ["B"]
    assert s.events["A"].result is a_before
    assert s.events["B"].status in ("replanned", "needs attention")
    check_no_conflict(s)


def test_a_closed_road_is_closed_for_both():
    s = make_session()
    s.dispatch_all()
    p = next(p for p in s.events["A"].result["assignments"] if len(p["route"]["path"]) > 1)
    assert "A" in s.close_road("A", p["incident_id"])
    check_no_conflict(s)                                  # also validates B against A's new closure


def test_scenario_1_damage_model_is_unchanged_by_scenario_2():
    G = make_graph()
    before = generate_event(G, (31.602, -7.998), 6.0)
    make_session().dispatch_all()
    after = generate_event(G, (31.602, -7.998), 6.0)
    assert before == after
    assert before["incidents"][0]["id"] == "INC-001"
