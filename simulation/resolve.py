"""Turns text hints from field reports into real objects on the map (streets, hospitals, nodes).

The LLM only extracts words; this module decides whether they match something that exists.
Nothing is guessed: no match means 'unresolved'.

Arabic: some map names hold both scripts ("Avenue Hassan II شارع الحسن الثاني"), so each script is indexed
on its own. data/names_ar.csv gives the Arabic names of the places the map only knows in Latin letters.
"""
import csv
import difflib
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from simulation.earthquake import haversine_km


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


NAMES_AR = Path(__file__).resolve().parent.parent / "data" / "names_ar.csv"
# An Arabic phrase, including numbers inside it ("شارع 11 يناير")
AR_RUN = re.compile(r"[\u0600-\u06FF](?:[\u0600-\u06FF\d\s]*[\u0600-\u06FF])?")
AR_SPELLING = str.maketrans("ىئؤةگ٠١٢٣٤٥٦٧٨٩", "ييوهك0123456789")


def _norm_ar(s):
    """The Arabic words (and numbers) of a text, with spelling variants unified; "" if it has no Arabic."""
    s = unicodedata.normalize("NFKC", str(s))
    if not AR_RUN.search(s):
        return ""
    s = s.translate(AR_SPELLING)
    s = re.sub("[أإآٱ]", "ا", s)
    s = re.sub(r"[\u0640\u064B-\u065F\u0670]", "", s)          # tatweel and vowel marks
    s = re.sub(r"[^\u0621-\u064A0-9]+", " ", s)
    s = re.sub(r"\bابن\b", "بن", s)
    s = re.sub(r"\bعبد ال", "عبدال", s)
    s = re.sub(r"\b(ال)?(?:كلينيك|عياده)\b", r"\1مصحه", s)
    return s.strip()


def _in_arabic(name, text):
    """True if a normalized Arabic name appears in a normalized text as whole words.
    The first word may carry attached particles: "بشارع" (on the street), "للمستشفى" (to the hospital)."""
    if name.startswith("ال"):
        pattern = r"[وف]?(?:[بك]?ال|لل)" + re.escape(name[2:])
    else:
        pattern = r"[وف]?[بلك]?" + re.escape(name)
    return re.search(rf"\b{pattern}\b", text) is not None


@lru_cache(maxsize=None)
def _arabic_names(kind):
    """{normalized map name: [normalized Arabic names]} from data/names_ar.csv; kind = street | hospital."""
    out = {}
    with open(NAMES_AR, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] == kind:
                out.setdefault(_norm(row["map_name"]), []).extend(
                    _norm_ar(n) for n in row["arabic_names"].split(";"))
    return out


def norm_hint(s):
    """Comparison key for a hint in any script."""
    return f"{_norm(s)} {_norm_ar(s)}".strip()


def edge_name_index(G):
    """{normalized street name: [(u, v), ...]} built from the road graph's 'name' tags.
    A street has one key per script: Latin letters, and Arabic when the map or names_ar.csv has it."""
    idx = {}
    arabic = _arabic_names("street")
    for u, v, d in G.edges(data=True):
        names = d.get("name")
        if not names:
            continue
        for n in (names if isinstance(names, list) else [names]):
            latin = _norm(AR_RUN.sub(" ", str(n)))
            in_map = _norm_ar(" ".join(AR_RUN.findall(str(n))))      # without the numbers of the Latin part
            for key in {latin, in_map, *arabic.get(latin, [])}:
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
    t, ar = _norm(text), _norm_ar(text)
    return sorted((n for n in idx if (n in t if n.isascii() else _in_arabic(n, ar))), key=len, reverse=True)


TOWN_STREET = {"avenue", "av", "ave", "boulevard", "bd", "bvd", "blvd", "rue"}      # people mix these up, unlike "route"
SMALL = {"de", "du", "des", "la", "le", "les", "l", "d"}


def street_of_any_type(idx, text):
    """The one map street that "Avenue X" can mean when the map calls it "Boulevard X" or "Boulevard First-name X".
    None when no street or several streets fit, or when the text is not a street ("medina")."""
    words = _norm(text).split()
    if not words or words[0] not in TOWN_STREET:
        return None
    wanted = set(words) - TOWN_STREET - SMALL - {"marrakech", "marrakesh"}
    fits = [n for n in idx if n.isascii() and n.split()[0] in TOWN_STREET and wanted <= set(n.split())] if wanted else []
    return fits[0] if len(fits) == 1 else None


def resolve_road(G, idx, hint, near=None, exclude=()):
    """Returns (street name, (u, v)) or None if the street is unknown.
    (u, v) is None when every known piece of that street is in 'exclude' (already closed).
    'near' = (lat, lon) is used to pick the closest piece."""
    found = street_names_in(idx, hint)
    name = found[0] if found else None
    if not name:
        # Latin only: in Arabic, different streets are too alike ("محمد الخامس" / "محمد السادس") to guess
        close = difflib.get_close_matches(_norm(hint), [n for n in idx if n.isascii()], n=1, cutoff=0.8)
        name = close[0] if close else None
    if not name:
        return None
    return name, _nearest_edge(G, idx[name], near, exclude)


def resolve_hospital(hospitals, hint):
    """Returns the hospital row (a Series) or None."""
    names = {_norm(r.name): r for r in hospitals.itertuples()}
    ar = _norm_ar(hint)
    found = [(len(a), n) for n in names for a in _arabic_names("hospital").get(n, []) if _in_arabic(a, ar)]
    if found:
        rid = names[max(found)[1]].hospital_id          # the longest, most specific name wins
        return hospitals[hospitals["hospital_id"] == rid].iloc[0]
    t = _norm(hint)
    if len(t) < 5:
        return None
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