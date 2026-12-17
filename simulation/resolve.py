"""Turns text hints from field reports into real objects on the map (streets, hospitals, nodes).

The LLM only extracts words; this module decides whether they match something that exists.
Nothing is guessed: no match means 'unresolved'.
"""
import difflib
import re
import unicodedata

from simulation.earthquake import haversine_km


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edge_name_index(G):
    """{normalized street name: [(u, v), ...]} built from the road graph's 'name' tags."""
    idx = {}
    for u, v, d in G.edges(data=True):
        names = d.get("name")
        if not names:
            continue
        for n in (names if isinstance(names, list) else [names]):
            key = _norm(n)
            if len(key) >= 5:
                idx.setdefault(key, []).append((u, v))
    return idx


def _mid(G, u, v):
    return ((G.nodes[u]["y"] + G.nodes[v]["y"]) / 2, (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2)


def _nearest_edge(G, edges, near, exclude=()):
    """Closest piece of a street that is not in 'exclude' (a set of frozenset({u, v})); None if all excluded."""
    edges = [e for e in edges if frozenset(e) not in exclude]
    if not edges:
        return None
    if not near:
        return edges[0]
    return min(edges, key=lambda e: haversine_km(near[0], near[1], *_mid(G, *e)))


def street_names_in(idx, text):
    """Known street names that appear in a text, longest first."""
    t = _norm(text)
    return sorted((n for n in idx if n in t), key=len, reverse=True)


def resolve_road(G, idx, hint, near=None, exclude=()):
    """Returns (street name, (u, v)) or None if the street is unknown.
    (u, v) is None when every known piece of that street is in 'exclude' (already closed).
    'near' = (lat, lon) is used to pick the closest piece."""
    t = _norm(hint)
    if not t:
        return None
    found = street_names_in(idx, t)
    name = found[0] if found else None
    if not name:
        close = difflib.get_close_matches(t, list(idx), n=1, cutoff=0.8)
        name = close[0] if close else None
    if not name:
        return None
    return name, _nearest_edge(G, idx[name], near, exclude)


def resolve_hospital(hospitals, hint):
    """Returns the hospital row (a Series) or None."""
    t = _norm(hint)
    if len(t) < 5:
        return None
    names = {_norm(r.name): r for r in hospitals.itertuples()}
    for n, r in names.items():
        if t in n or n in t:
            return hospitals[hospitals["hospital_id"] == r.hospital_id].iloc[0]
    close = difflib.get_close_matches(t, list(names), n=1, cutoff=0.7)
    if close:
        rid = names[close[0]].hospital_id
        return hospitals[hospitals["hospital_id"] == rid].iloc[0]
    return None


def resolve_location(G, idx, hospitals, hint, near=None):
    """A hospital name or a street name becomes a map location, or None."""
    h = resolve_hospital(hospitals, hint)
    if h is not None:
        n = int(h["node"])
        nbrs = [w for w in G.successors(n) if w != n]
        if nbrs:
            n = nbrs[0]                # one block from the hospital, so travel time is not 0.0 min
        return {"node": n, "lat": G.nodes[n]["y"], "lon": G.nodes[n]["x"], "label": h["name"]}
    r = resolve_road(G, idx, hint, near)
    if r and r[1]:
        name, (u, v) = r
        return {"node": u, "lat": G.nodes[u]["y"], "lon": G.nodes[u]["x"], "label": name}
    return None