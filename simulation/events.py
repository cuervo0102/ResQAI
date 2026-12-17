from simulation.routing import edge_coords, route

def close_road_on_route(G, route_dict, group="event", closed_roads=()):
    """Close a road piece on a route, preferring one that leaves an alternative path."""
    path = route_dict["path"]
    if len(path) < 2:
        return None
    mid = (len(path) - 1) // 2
    order = sorted(range(len(path) - 1), key=lambda k: abs(k - mid))
    u, v = path[mid], path[mid + 1]                
    for k in order:
        cand = {"u": path[k], "v": path[k + 1]}
        if route(G, path[0], path[-1], list(closed_roads) + [cand]):
            u, v = path[k], path[k + 1]
            break
    return {"u": u, "v": v, "group": group,
            "coords": [list(c) for c in edge_coords(G, u, v)]}





def set_unavailable(ambulances, ambulance_id):
    df = ambulances.copy()
    df.loc[df["ambulance_id"] == ambulance_id, "status"] = "unavailable"
    return df


def _fmt(p):
    return f"{p['ambulance_id']} from {p['from']} ({p['minutes']} min)"


def diff_plans(old, new):
    """Human-readable list of what changed between two plans."""
    o = {p["incident_id"]: p for p in old}
    n = {p["incident_id"]: p for p in new}
    rows = []
    for iid in sorted(set(o) | set(n)):
        a, b = o.get(iid), n.get(iid)
        if a and b:
            if a["ambulance_id"] != b["ambulance_id"]:
                change = "reassigned"
                detail = f"{a['minutes']} -> {b['minutes']} min"
            elif a["route"]["path"] != b["route"]["path"]:
                ea = set(zip(a["route"]["path"][:-1], a["route"]["path"][1:]))
                eb = set(zip(b["route"]["path"][:-1], b["route"]["path"][1:]))
                delta = round((b["minutes"] - a["minutes"]) * 60)
                change = "rerouted"
                detail = f"{len(eb - ea)} new road pieces, {delta:+d} seconds"
            else:
                continue
            rows.append({"incident": iid, "change": change, "detail": detail,
                         "before": _fmt(a), "after": _fmt(b)})
        elif a and not b:
            rows.append({"incident": iid, "change": "now uncovered", "detail": "",
                         "before": _fmt(a), "after": "-"})
        elif b and not a:
            rows.append({"incident": iid, "change": "newly covered", "detail": "",
                         "before": "-", "after": _fmt(b)})
    return rows