import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from simulation.routing import _closed_set, route


def coverage_info(G, ambulances, incidents, closed_roads=()):
    """Returns (max_coverable, reach_pairs).

    max_coverable = the largest number of incidents that can each get a different ambulance, given
    availability and the roads that are open (bipartite matching). An ambulance cut off from every incident
    does not count. reach_pairs = set of (ambulance_id, incident_id) that have a route.
    """
    free = ambulances[ambulances["status"] == "available"]
    cache, pairs, rows, cols = {}, set(), [], []
    for j, inc in enumerate(incidents):
        for i, a in enumerate(free.itertuples()):
            key = (a.node, inc["node"])
            if key not in cache:
                cache[key] = route(G, a.node, inc["node"], closed_roads) is not None
            if cache[key]:
                pairs.add((a.ambulance_id, inc["id"]))
                rows.append(i)
                cols.append(j)
    if not rows:
        return 0, pairs
    m = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(free), len(incidents)))
    return int((maximum_bipartite_matching(m, perm_type="column") >= 0).sum()), pairs


def validate_plan(assignments, ambulances, incidents, closed_roads=(),
                  unreachable_ids=(), priorities=None, coverage=None):
    """Deterministic checks of hard constraints. This is the final authority: no LLM can override it.

    unreachable_ids: incidents no ambulance can reach (not an error; they are escalated).
    priorities: {incident_id: priority}; if omitted, taken from the incidents' 'priority' field.
    coverage: result of coverage_info(); makes the coverage and priority rules exact when some ambulances
    are cut off from every incident. Without it a simpler, stricter bound is used.
    """
    errors = []
    closed = _closed_set(closed_roads)
    known = set(ambulances["ambulance_id"])
    available = set(ambulances.loc[ambulances["status"] == "available", "ambulance_id"])
    known_inc = {i["id"] for i in incidents}
    unreachable = set(unreachable_ids)
    if priorities is None:
        priorities = {i["id"]: i["priority"] for i in incidents if "priority" in i}

    used_amb, used_inc = {}, {}
    for a in assignments:
        amb, inc = a["ambulance_id"], a["incident_id"]
        if amb not in known:
            errors.append(f"unknown_ambulance: {amb}")
        elif amb not in available:
            errors.append(f"unavailable_ambulance: {amb}")
        if inc not in known_inc:
            errors.append(f"unknown_incident: {inc}")
        used_amb.setdefault(amb, []).append(inc)
        used_inc.setdefault(inc, []).append(amb)

        r = a.get("route")
        if not r:
            errors.append(f"no_route: {amb} -> {inc}")
        elif any((u, v) in closed for u, v in zip(r["path"][:-1], r["path"][1:])):
            errors.append(f"closed_road_on_route: {amb} -> {inc}")

    for amb, incs in used_amb.items():
        if len(incs) > 1:
            errors.append(f"duplicate_assignment: {amb} -> {incs}")
    for inc, ambs in used_inc.items():
        if len(ambs) > 1:
            errors.append(f"duplicate_incident: {inc} <- {ambs}")

    covered = {a["incident_id"] for a in assignments if a["incident_id"] in known_inc}
    reachable = [i["id"] for i in incidents if i["id"] not in unreachable]
    expected = min(len(reachable), len(available))
    if coverage is not None:
        expected = min(expected, coverage[0])
    covered_reachable = covered & set(reachable)
    amb_of = {a["incident_id"]: a["ambulance_id"] for a in assignments}

    if len(covered_reachable) < expected:
        missing = [i for i in reachable if i not in covered]
        errors.append(f"under_coverage: {len(covered_reachable)} covered but at least "
                      f"{expected} possible; uncovered: {missing}")
    elif priorities:
        for u in (i for i in reachable if i not in covered):
            worse = [c for c in covered_reachable
                     if priorities.get(c, 99) > priorities.get(u, 99)
                     and (coverage is None or (amb_of.get(c), u) in coverage[1])]   # a swap must be possible
            if worse:
                errors.append(f"priority_inversion: {u} (priority {priorities.get(u)}) left "
                              f"uncovered while lower-priority {worse[0]} is covered")
                break
    return errors