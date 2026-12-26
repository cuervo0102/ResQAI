import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from simulation.routing import route

BIG = 1e6      # cost used when an incident is unreachable from an ambulance
STICKY = 1.0   # minutes of bonus for keeping the ambulance already assigned to an incident


def _ranked(incidents):
    if incidents and all("priority" in i for i in incidents):
        return sorted(incidents, key=lambda i: i["priority"])
    return sorted(incidents, key=lambda i: -i["raw_damage"])


def _match_size(reach, n_free, cols):
    """Largest number of the given incidents (columns) that can get different ambulances."""
    r, c = [], []
    for k, j in enumerate(cols):
        for i in range(n_free):
            if reach[(i, j)]:
                r.append(i)
                c.append(k)
    if not r:
        return 0
    m = csr_matrix((np.ones(len(r)), (r, c)), shape=(n_free, len(cols)))
    return int((maximum_bipartite_matching(m, perm_type="column") >= 0).sum())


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

    ranked = _ranked(incidents)
    reach = {(i, j): r_of(a.node, inc["node"]) is not None
             for j, inc in enumerate(ranked) for i, a in enumerate(free.itertuples())}
    selected = []                      # most urgent first, but only incidents that keep the set matchable
    for j in range(len(ranked)):
        if _match_size(reach, len(free), selected + [j]) == len(selected) + 1:
            selected.append(j)
    chosen = [ranked[j] for j in selected]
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