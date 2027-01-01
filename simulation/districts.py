"""Districts of Marrakech (data/districts.csv, positions from OpenStreetMap): Guéliz, Médina, Annakhil...

A district is the least precise place a report can give, so it comes after the landmark and the street, and the
result always asks to confirm where exactly. "also" lists the other places that the bare name can mean.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

from simulation.landmarks import STREET_WORDS
from simulation.resolve import _in_arabic, _norm, _norm_ar

FILE = Path(__file__).resolve().parent.parent / "data" / "districts.csv"
DISTRICT_WORDS = {"quartier", "district", "arrondissement", "hay", "hey", "7ay", "7ey", "zone", "area", "neighborhood", "neighbourhood"}
DISTRICT_AR = re.compile(r"\b(?:ال)?(?:حي|مقاطعه)\b|\b[بف](?:ال)?حي\b")
LINK = {"de", "du", "d", "la", "l", "le", "al", "el"}


@lru_cache(maxsize=None)
def load_districts(path=FILE):
    """[{name, latin: [..], arabic: [..], also, lat, lon}]; a missing file counts as empty."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{"name": r["name"], "also": r["also"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                 "latin": sorted({_norm(n) for n in (r["name"] + ";" + r["other_names"]).split(";") if _norm(n)}),
                 "arabic": sorted({_norm_ar(n) for n in r["arabic_names"].split(";") if _norm_ar(n)})}
                for r in csv.DictReader(f)]


def _named(district, text):
    """(longest name of the district in the text, a word such as "quartier" comes with it), or ("", False)."""
    t, ar = _norm(text), _norm_ar(text)
    for name in sorted(district["latin"], key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(name)}\b", t):
            before = [w for w in t[:m.start()].split() if w not in LINK][-1:]
            if not set(before) & STREET_WORDS:                       # "avenue de la Ménara" is the avenue
                return name, bool(set(before) & DISTRICT_WORDS)
    for name in sorted(district["arabic"], key=len, reverse=True):
        if ar and _in_arabic(name, ar):
            return name, DISTRICT_AR.search(ar) is not None
    return "", False


def find_district(districts, texts):
    """(district, "") | (None, reason) | (None, ""): found, unclear, or no district named."""
    found = [(d, *_named(d, t)) for t in texts for d in districts]
    found = [x for x in found if x[1]]
    found = [x for x in found if not any(x[1] != y[1] and re.search(rf"\b{re.escape(x[1])}\b", y[1]) for y in found)]
    found = [x for x in found if not any(x[0] is not y[0] and re.search(rf"\b{re.escape(_norm(x[0]['name']))}\b", _norm(y[0]["name"]))
                                         for y in found)]                 # "Massira 1" is more precise than "Massira"
    names = list(dict.fromkeys(d["name"] for d, *_ in found))
    if not found:
        return None, ""
    if len(names) > 1:
        return None, f"several districts are named: {', '.join(names)}"
    district = found[0][0]
    for text in texts:                                                   # "Massira 7" is not the whole of Massira
        m = re.search(rf"\b{re.escape(found[0][1])} (\d+)\b", f"{_norm(text)} | {_norm_ar(text)}")
        if m and any(re.fullmatch(rf"{re.escape(names[0])} \d+", d["name"]) for d in districts):
            return None, f"there is no {names[0]} {m.group(1)} on the map: ask which one"
    if district["also"] and not any(said for *_, said in found):
        return None, f"{names[0]} can be the district, {district['also']}: ask which one"
    return district, ""


def without_district(district, text):
    """"Rue X, Guéliz" -> "Rue X", to look for the street alone."""
    t = _norm(text)
    for name in sorted(district["latin"], key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(name)}\b", " ", t)
    return " ".join(w for w in t.split() if w not in DISTRICT_WORDS)
