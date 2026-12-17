import numpy as np
from scipy.optimize import linear_sum_assignment
from simulation.routing import route

BIG = 1e6      
STICKY = 1.0   


def _ranked(incidents):
    if incidents and all("priority" in i for i in incidents):
        return sorted(incidents, key=lambda i: i["priority"])
    return sorted(incidents, key=lambda i: -i["raw_damage"])


def baseline_dispatch(G, ambulances, incidents, closed_roads=(), previous=None):
    """Non-agentic dispatcher: Hungarian algorithm on real travel times.

    Under a resource shortage only the highest-priority reachable incidents are served.
    'previous' is the plan already dispatched: keeping an assignment gets a small bonus, so a replan
    changes only what the new situation forces (ambulances already driving are not shuffled for nothing).
    """
    prev_map = {p["incident_id"]: p["ambulance_id"] for p in (previous or [])}
    free = ambulances[ambulances["status"] == "available"].reset_index(drop=True)
    if free.empty or not incidents:
        return []

    cache = {}

    def r_of(a_node, i_node):
        key = (a_node, i_node)
        if key not in cache:
            cache[key] = route(G, a_node, i_node, closed_roads)
        return cache[key]

    reachable = [i for i in _ranked(incidents)
                 if any(r_of(n, i["node"]) for n in free["node"].unique())]
    chosen = reachable[:len(free)]
    if not chosen:
        return []

    cost = np.full((len(free), len(chosen)), BIG)
    for j, inc in enumerate(chosen):
        weight = 1.0 + inc["raw_damage"]
        for i, a in enumerate(free.itertuples()):
            r = r_of(a.node, inc["node"])
            if r:
                c = r["minutes"] * weight
                if prev_map.get(inc["id"]) == a.ambulance_id:
                    c -= STICKY
                cost[i, j] = c

    rows, cols = linear_sum_assignment(cost)
    plan = []
    for i, j in zip(rows, cols):
        if cost[i, j] >= BIG:
            continue
        r = r_of(free.loc[i, "node"], chosen[j]["node"])
        plan.append({
            "incident_id": chosen[j]["id"],
            "ambulance_id": free.loc[i, "ambulance_id"],
            "from": free.loc[i, "hospital_name"],
            "minutes": r["minutes"],
            "route": r,
        })
    return sorted(plan, key=lambda x: x["incident_id"])


def plan_metrics(plan, incidents):
    by_id = {i["id"]: i for i in incidents}
    total = sum(p["minutes"] for p in plan)
    weighted = sum(p["minutes"] * (1 + by_id[p["incident_id"]]["raw_damage"])
                   for p in plan if p["incident_id"] in by_id)
    return {"assigned": len(plan), "total_minutes": round(total, 1),
            "weighted_cost": round(weighted, 1)}