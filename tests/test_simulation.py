from simulation.routing import route, nearest_ambulances
from simulation.baseline import baseline_dispatch
from simulation.validation import validate_plan
from simulation.events import close_road_on_route, set_unavailable, diff_plans
from agents.assessment_agent import rule_based_assessment, _merge
from tests.helpers import make_graph, make_ambulances, make_incidents, road, nid


def assessed():
    inc = make_incidents()
    return _merge(inc, rule_based_assessment(inc))


def test_route_basic():
    G = make_graph()
    r = route(G, nid(0, 0), nid(4, 4))
    assert r["minutes"] == 8.0


def test_route_avoids_closed_road():
    G = make_graph()
    closed = [road(G, nid(0, 0), nid(0, 1))]
    r = route(G, nid(0, 0), nid(0, 4), closed)
    assert r["minutes"] == 6.0
    assert (nid(0, 0), nid(0, 1)) not in list(zip(r["path"][:-1], r["path"][1:]))


def test_route_none_when_cut_off():
    G = make_graph()
    closed = [road(G, nid(3, 4), nid(4, 4)), road(G, nid(4, 3), nid(4, 4))]
    assert route(G, nid(0, 0), nid(4, 4), closed) is None


def test_nearest_groups_by_hospital():
    G, amb = make_graph(), make_ambulances()
    res = nearest_ambulances(G, amb, nid(2, 2), k=5)
    h1 = next(r for r in res if r["home"] == "Hospital One")
    assert h1["units_available"] == 2


def test_baseline_covers_all_and_validates():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    assert len(plan) == 3
    assert len({p["ambulance_id"] for p in plan}) == 3
    assert validate_plan(plan, amb, inc) == []


def test_baseline_shortage_serves_most_urgent():
    G, inc = make_graph(), assessed()
    amb = make_ambulances()
    amb.loc[amb["ambulance_id"] != "AMB-001", "status"] = "unavailable"
    plan = baseline_dispatch(G, amb, inc)
    assert [p["incident_id"] for p in plan] == ["INC-001"]
    assert validate_plan(plan, amb, inc) == []


def test_validator_duplicate_ambulance():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    plan[1] = {**plan[1], "ambulance_id": plan[0]["ambulance_id"]}
    errs = validate_plan(plan, amb, inc)
    assert any(e.startswith("duplicate_assignment") for e in errs)


def test_validator_unavailable_ambulance():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    amb2 = set_unavailable(amb, plan[0]["ambulance_id"])
    errs = validate_plan(plan, amb2, inc)
    assert any(e.startswith("unavailable_ambulance") for e in errs)


def test_validator_closed_road_on_route():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    closed = [close_road_on_route(G, plan[0]["route"])]
    errs = validate_plan(plan, amb, inc, closed)
    assert any(e.startswith("closed_road_on_route") for e in errs)


def test_validator_under_coverage():
    amb, inc = make_ambulances(), assessed()
    errs = validate_plan([], amb, inc)
    assert any(e.startswith("under_coverage") for e in errs)


def test_validator_priority_inversion():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    amb.loc[amb["ambulance_id"] != "AMB-001", "status"] = "unavailable"
    full = baseline_dispatch(G, make_ambulances(), inc)
    wrong = [p for p in full if p["incident_id"] == "INC-003"]       
    wrong[0] = {**wrong[0], "ambulance_id": "AMB-001"}
    errs = validate_plan(wrong, amb, inc)
    assert any(e.startswith("priority_inversion") for e in errs)


def test_unreachable_is_not_an_error():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    closed = [road(G, nid(1, 2), nid(2, 2)), road(G, nid(3, 2), nid(2, 2)),
              road(G, nid(2, 1), nid(2, 2)), road(G, nid(2, 3), nid(2, 2))]
    plan = baseline_dispatch(G, amb, inc, closed)
    assert "INC-001" not in {p["incident_id"] for p in plan}
    assert validate_plan(plan, amb, inc, closed, unreachable_ids=["INC-001"]) == []


def test_close_road_changes_route():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    closed = [close_road_on_route(G, plan[0]["route"])]
    new = baseline_dispatch(G, amb, inc, closed)
    assert validate_plan(new, amb, inc, closed) == []
    assert diff_plans(plan, new) != [] or new[0]["route"]["path"] != plan[0]["route"]["path"]


def test_diff_plans_detects_reassignment():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    amb2 = set_unavailable(amb, plan[0]["ambulance_id"])
    new = baseline_dispatch(G, amb2, inc)
    assert any(d["incident"] == plan[0]["incident_id"] for d in diff_plans(plan, new))





def test_baseline_replan_keeps_unaffected_assignments():
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    plan = baseline_dispatch(G, amb, inc)
    amb2 = set_unavailable(amb, plan[0]["ambulance_id"])           
    new = baseline_dispatch(G, amb2, inc, previous=plan)
    old_map = {p["incident_id"]: p["ambulance_id"] for p in plan}
    new_map = {p["incident_id"]: p["ambulance_id"] for p in new}
    changed = [i for i in old_map if old_map[i] != new_map.get(i)]
    assert changed == [plan[0]["incident_id"]]                     
    assert validate_plan(new, amb2, inc) == []



def test_cut_off_ambulances_do_not_cause_a_false_under_coverage():
    from simulation.validation import coverage_info
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    # AMB-003 (corner 0,4) and AMB-004 (corner 4,4) are cut off from every incident
    closed = [road(G, nid(0, 3), nid(0, 4)), road(G, nid(1, 4), nid(0, 4)),
              road(G, nid(3, 4), nid(4, 4)), road(G, nid(4, 3), nid(4, 4))]
    plan = baseline_dispatch(G, amb, inc, closed)
    assert {p["incident_id"] for p in plan} == {"INC-001", "INC-002"}      # the two most urgent
    cov = coverage_info(G, amb, inc, closed)
    assert cov[0] == 2
    old_style = validate_plan(plan, amb, inc, closed)                      # without coverage: false alarm
    assert any(e.startswith("under_coverage") for e in old_style)
    assert validate_plan(plan, amb, inc, closed, coverage=cov) == []


def test_validator_still_flags_real_under_coverage_with_coverage_info():
    from simulation.validation import coverage_info
    G, amb, inc = make_graph(), make_ambulances(), assessed()
    cov = coverage_info(G, amb, inc, [])
    assert cov[0] == 3
    errs = validate_plan([], amb, inc, [], coverage=cov)
    assert any(e.startswith("under_coverage") for e in errs)