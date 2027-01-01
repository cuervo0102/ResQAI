"""Schools, mosques, markets and other named places (data/landmarks.csv, from OpenStreetMap).
data/landmarks_extra.csv holds the short names people use for them, such as FST or "fac de droit"; edit it by hand.

"Lycée Victor Hugo, route de Targa" is the school, not some point of the street. Like the streets, a landmark is
never guessed: its name must be in the report, and when two distant places fit, the street decides or a human does.
"""
import csv
import math
import re
from functools import lru_cache
from pathlib import Path

from simulation.earthquake import haversine_km
from simulation.resolve import SMALL, _in_arabic, _norm, _norm_ar, street_names_in
from simulation.routing import edge_coords

FILE = Path(__file__).resolve().parent.parent / "data" / "landmarks.csv"
SAME_PLACE_KM = 0.3          # OpenStreetMap often has a place twice (the ground and the building)
NEAR_STREET_KM = 0.25
FAR_FROM_STREET_KM = 0.35    # beyond this, the report's place and street do not go together
STREET_WORDS = {"avenue", "av", "ave", "boulevard", "bd", "blvd", "rue", "route", "derb"}
CITY = {"marrakech", "marrakesh"}           # OpenStreetMap calls the train station just "Marrakech"
KIND_WORDS = {
    "school": "lycee lyce ecole college madrasa madrassa school groupe scolaire institut",
    "university": "universite faculte fac university",
    "mosque": "mosquee mosque jamaa jame3 jam3 masjid",
    "station": "gare station mahatta",
    "market": "marche souk souq suk market supermarche hypermarche mall",
    "hotel": "hotel riad", "pharmacy": "pharmacie pharmacy", "bank": "banque bank", "park": "jardin parc garden park",
    "stadium": "stade stadium complexe", "police": "commissariat police", "post": "poste", "museum": "musee museum",
    "food": "cafe restaurant", "cinema": "cinema theatre", "library": "bibliotheque library",
}
KIND_OF = {w: kind for kind, words in KIND_WORDS.items() for w in words.split()}
FILLER = {"qualifiant", "collegial", "prive", "privee", "el", "al", "et"} | SMALL


def _spelling(text):
    return re.sub(r"\b(mohamed|mohamad|muhammad)\b", "mohammed", text)


@lru_cache(maxsize=None)
def load_landmarks(path=None):
    """[{name, latin: [..], arabic: [..], alone: {..}, kind, lat, lon}]; a missing file counts as empty.
    alone = one-word names that are enough by themselves: "FST", unlike "Toubkal"."""
    if path is None:
        return load_landmarks(FILE.with_name("landmarks_extra.csv")) + load_landmarks(FILE)
    if not Path(path).exists():
        return []
    extra = Path(path).stem.endswith("_extra")
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            names = [n for n in (row["name"], row["name_fr"], row["name_en"], row["name_ar"]) if n]
            short = [s for n in names for s in re.findall(r"\(([A-Z]{3,})\)", n)]          # "... (FSTG)"
            latin = {_spelling(_norm(re.sub(r"\([^)]*\)", " ", n))) for n in names} | {_norm(s) for s in short}
            out.append({"name": row["name_fr"] or row["name"], "kind": row["kind"],
                        "latin": sorted(n for n in latin if len(n) >= 3),
                        "alone": {_norm(s) for s in short} | ({_norm(row["name"])} if extra else set()),
                        "arabic": sorted({_norm_ar(n) for n in names if len(_norm_ar(n)) >= 4}),
                        "lat": float(row["lat"]), "lon": float(row["lon"])})
    return out


def kinds_in(text, idx=None):
    """Kinds of landmark that a text names with a common word: lycée -> school. With idx, street names don't count."""
    words = (_norm(text) if idx is None else _without_streets(idx, text)).split()
    return {KIND_OF[w] for w in words if w in KIND_OF}


def _without_streets(idx, text):
    """The words of a text without its known street names: "Boulevard Mohammed V" is not "Lycée Mohammed V"."""
    t = _norm(text)
    for street in street_names_in(idx, text):
        if street.isascii():
            t = re.sub(rf"\b{re.escape(street)}\b", " | ", t)
    return _spelling(t)


def _fit(place, words, phrase, arabic, kinds):
    """How many telling words of the place's name are in the text; 0 when it is not this place."""
    best = 0
    phrase = " ".join(w for w in phrase.split() if w not in FILLER)                     # "Carré d'Eden" = "Carré Eden"
    for name in place["latin"]:
        name = " ".join(w for w in name.split() if w not in FILLER)
        telling = [w for w in name.split() if w not in KIND_OF and w not in CITY]
        if name in CITY and place["kind"] == "station" and "station" in kinds and words & CITY and "routiere" not in words:
            best = max(best, 1)
        if not telling:
            continue
        # One word is too little: "Toubkal" is also a restaurant and "Agdal" a café. The kind must be named too.
        enough = " " in name or name in place["alone"]
        m = re.search(rf"\b{re.escape(name)}\b", phrase) if enough else None
        whole = m and not set(phrase[:m.start()].split()[-1:]) & STREET_WORDS
        own = {KIND_OF[w] for w in name.split() if w in KIND_OF} | {place["kind"]}
        named = kinds & own and set(telling) <= words
        if whole or named:
            best = max(best, len(telling) + (0.5 if whole else 0) + (0.25 if named else 0))
    for name in place["arabic"]:
        if len(name.split()) >= 2 and arabic and _in_arabic(name, arabic):
            best = max(best, len(name.split()))
    return best


def find_landmark(landmarks, idx, G, texts):
    """(place, note) | (None, reason) | (None, ""): found, several places fit, or no landmark of the map is named."""
    found = []
    for text in texts:
        phrase, arabic, kinds = _without_streets(idx, text), _norm_ar(text), kinds_in(text)
        for p in landmarks:
            score = _fit(p, set(phrase.split()), phrase, arabic, kinds)
            if score:
                found.append((score, p))
    if not found:
        return None, ""
    top = max(s for s, _ in found)
    places = [p for s, p in found if s == top]

    def one_place(ps):
        return all(haversine_km(ps[0]["lat"], ps[0]["lon"], p["lat"], p["lon"]) <= SAME_PLACE_KM for p in ps)
    edges = [e for t in texts for s in street_names_in(idx, t)[:1] for e in idx[s]]
    if one_place(places):
        return places[0], street_note(places[0], idx, G, texts)
    if edges:
        near = [p for p in places if nearest_road(G, p["lat"], p["lon"], edges)[1] <= NEAR_STREET_KM]
        if near and one_place(near):
            return near[0], ""
    return None, f"several places on the map are called {places[0]['name']}"


def street_note(place, idx, G, texts):
    """A warning when the report also names a street that is far from the place, else ""."""
    edges = [e for t in texts for s in street_names_in(idx, t)[:1] for e in idx[s]]
    far = nearest_road(G, place["lat"], place["lon"], edges)[1] if edges else 0
    street = next((s for t in reversed(texts) for s in street_names_in(idx, t)[:1]), "")
    return f". The report also says {street}, which is {far:.1f} km from there: confirm the place" if far > FAR_FROM_STREET_KM else ""


def nearest_road(G, lat, lon, edges=None):
    """(closest end of the closest road, distance to that road in km)."""
    kx, ky = 111.32 * math.cos(math.radians(lat)), 110.57

    def xy(p):
        return (p[1] - lon) * kx, (p[0] - lat) * ky

    def away(a, b):
        (ax, ay), (bx, by) = xy(a), xy(b)
        dx, dy = bx - ax, by - ay
        t = max(0, min(1, -(ax * dx + ay * dy) / (dx * dx + dy * dy))) if dx or dy else 0
        return math.hypot(ax + t * dx, ay + t * dy)

    best = None
    for u, v in edges if edges is not None else G.edges():
        pts = edge_coords(G, u, v)
        d = min(away(a, b) for a, b in zip(pts[:-1], pts[1:]))
        if best is None or d < best[0]:
            best = (d, u, v)
    d, u, v = best
    return min((u, v), key=lambda n: math.hypot(*xy((G.nodes[n]["y"], G.nodes[n]["x"])))), d
