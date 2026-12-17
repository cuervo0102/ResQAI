from simulation.routing import _closed_set


def validate_plan(assignments, ambulances, incidents, closed_roads=(),
                  unreachable_ids=(), priorities=None):
    """Deterministic checks of hard constraints. This is the final authority: no LLM can override it.

    unreachable_ids: incidents no ambulance can reach (not an error; they are escalated).
    priorities: {incident_id: priority}; if omitted, taken from the incidents' 'priority' field.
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
    covered_reachable = covered & set(reachable)

    if len(covered_reachable) < expected:
        missing = [i for i in reachable if i not in covered]
        errors.append(f"under_coverage: {len(covered_reachable)} covered but at least "
                      f"{expected} possible; uncovered: {missing}")
    elif priorities:
        for u in (i for i in reachable if i not in covered):
            worse = [c for c in covered_reachable
                     if priorities.get(c, 99) > priorities.get(u, 99)]
            if worse:
                errors.append(f"priority_inversion: {u} (priority {priorities.get(u)}) left "
                              f"uncovered while lower-priority {worse[0]} is covered")
                break
    return errors