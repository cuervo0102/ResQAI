import networkx as nx


def _closed_set(closed_roads):
    s = set()
    for c in closed_roads:
        s.add((c["u"], c["v"]))
        s.add((c["v"], c["u"]))
    return s


def _d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def edge_coords(G, u, v, edge=None):
    """Lat/lon points along a road edge, oriented from u to v and snapped to both nodes."""
    if edge is None:
        data = G.get_edge_data(u, v)
        edge = min(data.values(), key=lambda d: float(d.get("travel_time", 1e9)))
    start = (G.nodes[u]["y"], G.nodes[u]["x"])
    end = (G.nodes[v]["y"], G.nodes[v]["x"])
    geom = edge.get("geometry")
    if geom is None:
        return [start, end]
    pts = [(lat, lon) for lon, lat in geom.coords]
    if _d2(pts[0], start) > _d2(pts[-1], start):      
        pts.reverse()
    return [start] + pts[1:-1] + [end]


def _weight(closed):
    def w(u, v, edge_dict):
        if (u, v) in closed:
            return None                     
        return min(float(d.get("travel_time", 1e9)) for d in edge_dict.values())
    return w


def route(G, src, dst, closed_roads=()):
    wf = _weight(_closed_set(closed_roads))
    try:
        path = nx.shortest_path(G, src, dst, weight=wf)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    seconds = sum(wf(u, v, G[u][v]) for u, v in zip(path[:-1], path[1:]))
    coords = [(G.nodes[path[0]]["y"], G.nodes[path[0]]["x"])]
    for u, v in zip(path[:-1], path[1:]):
        coords.extend(edge_coords(G, u, v)[1:])
    return {"path": path, "minutes": round(seconds / 60, 2), "coords": coords}

def nearest_ambulances(G, ambulances, incident_node, closed_roads=(), k=3):
    """Closest hospitals with free ambulances, by real travel time (one row per hospital)."""
    by_hosp, cache = {}, {}
    for a in ambulances[ambulances["status"] == "available"].itertuples():
        if a.node not in cache:
            cache[a.node] = route(G, a.node, incident_node, closed_roads)
        r = cache[a.node]
        if not r:
            continue
        h = by_hosp.setdefault(a.home_hospital_id, {
            "home": a.hospital_name, "minutes": r["minutes"], "route": r, "units": []})
        h["units"].append(a.ambulance_id)

    results = [{"ambulance_id": h["units"][0], "home": h["home"], "minutes": h["minutes"],
                "units": h["units"], "units_available": len(h["units"]), "route": h["route"]}
               for h in by_hosp.values()]
    results.sort(key=lambda x: x["minutes"])
    return results[:k]