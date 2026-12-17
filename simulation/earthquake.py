import math
import numpy as np
from simulation.routing import edge_coords

REPORTS = {
    "severe": ["Building collapse, people trapped", "Multiple casualties reported",
               "Structural collapse near a busy street"],
    "moderate": ["Partial structural damage, injuries reported", "Wall collapse, several injured"],
    "minor": ["Minor injuries, cracked walls", "Light damage, a few people need help"],
}


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def damage_radius_km(magnitude):
    return 1.5 * (magnitude - 4.0)          


def generate_event(G, epicenter, magnitude, seed=42):
    """Returns incidents (with a raw damage score 0-1) and closed roads. No LLM involved."""
    rng = np.random.default_rng(seed)
    lat0, lon0 = epicenter
    R = damage_radius_km(magnitude)

    cands = []
    for n, d in G.nodes(data=True):
        dist = haversine_km(lat0, lon0, d["y"], d["x"])
        if dist <= R:
            cands.append((n, d["y"], d["x"], dist))

    incidents = []
    if cands:
        n_inc = min(len(cands), max(1, int(3 + (magnitude - 5) * 4)))
        w = np.array([math.exp(-c[3] / (R / 2)) for c in cands])
        w /= w.sum()
        for i in rng.choice(len(cands), size=n_inc, replace=False, p=w):
            node, lat, lon, dist = cands[i]
            raw = min(1.0, (magnitude - 4) / 3.5 * math.exp(-dist / R) * rng.uniform(0.8, 1.2))
            raw = round(float(raw), 2)
            kind = "severe" if raw >= 0.5 else "moderate" if raw >= 0.3 else "minor"
            incidents.append({
                "node": node, "lat": lat, "lon": lon,
                "raw_damage": raw,
                "people_affected": int(1 + raw * rng.integers(8, 20)),
                "report": str(rng.choice(REPORTS[kind])),
            })
        incidents.sort(key=lambda x: -x["raw_damage"])
        for k, inc in enumerate(incidents, 1):
            inc["id"] = f"INC-{k:03d}"

    p0 = 0.05 * (magnitude - 4.0)
    closed, tested, closed_keys, group = [], set(), set(), 0
    for u, v, d in list(G.edges(data=True)):
        key = frozenset((u, v))
        length = float(d.get("length", 0))
        if u == v or key in tested or not (40 <= length <= 600):
            continue
        tested.add(key)
        la = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2
        lo = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2
        dist = haversine_km(lat0, lon0, la, lo)
        if dist <= R and rng.random() < p0 * math.exp(-dist / R):
            group += 1
            for a, b in grow_chain(G, u, v, rng):
                k2 = frozenset((a, b))
                if k2 in closed_keys:
                    continue
                closed_keys.add(k2)
                closed.append({"u": a, "v": b, "group": group,
                               "coords": [list(c) for c in edge_coords(G, a, b)]})

    return {"epicenter": epicenter, "magnitude": magnitude, "radius_km": R,
            "incidents": incidents, "closed_roads": closed}



def grow_chain(G, u, v, rng, max_extra=3, max_len=500):
    """Extend a closed edge forward along the road so closures form a continuous stretch."""
    chain = [(u, v)]
    total = min(float(d.get("length", 0)) for d in G[u][v].values())
    prev, cur = u, v
    for _ in range(int(rng.integers(0, max_extra + 1))):
        nxt = [w for w in G.successors(cur) if w not in (prev, cur)]
        if not nxt:
            break
        w = nxt[int(rng.integers(len(nxt)))]
        seg = min(float(d.get("length", 0)) for d in G[cur][w].values())
        if total + seg > max_len:
            break
        chain.append((cur, w))
        total += seg
        prev, cur = cur, w
    return chain