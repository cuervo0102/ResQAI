"""The best-known places, however people write them, and names with a small spelling mistake.

data/famous_places.csv lists the usual Darija, French and Arabic spellings of each place ("jam3 lfna", "9asr lbahia");
"=gare" means that the word counts only when it is the whole place. Edit it by hand.
A close spelling ("lmasera 2", "koutobbia") is accepted for these places and for the districts only, when exactly one
fits; the result then says which words were read that way. Two that fit, or another number, go to a human.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

from simulation.districts import DISTRICT_WORDS
from simulation.landmarks import CITY, KIND_OF, STREET_WORDS
from simulation.resolve import _norm, _norm_ar

FILE = Path(__file__).resolve().parent.parent / "data" / "famous_places.csv"
ARTICLES = {"el", "al", "l", "la", "le", "les", "lel", "de", "du", "des", "d", "dial", "dyal"}
AROUND = ARTICLES | CITY | {"f", "fi", "7da", "hda", "9dam", "9edam", "quddam", "near",
                            "pres", "devant", "place", "sa7a", "sa7at", "saha", "sahat", "at", "in", "the", "a", "au"}
STREETS = STREET_WORDS | {"zan9a", "zan9at", "zanqat", "chari3", "charia", "tri9", "triq", "residence"}
CARE = {"clinique", "clinic", "polyclinique", "hopital", "hospital", "sbitar", "docteur", "cabinet"}
# Arabic words that make it another place: "صيدلية الكتبية" is a pharmacy
OTHER_AR = re.compile(r"\b[وف]?[بل]?(?:ال)?(?:شارع|زنقه|اقامه|اقامات|طريق|درب|صيدليه|مدرسه|ثانويه|اعداديه|مستشفي|مصحه|فندق|مقهي|مطعم|رياض|حمام|بنك)\b")
CHANGES = ((5, 1), (8, 2))          # letters that may differ, from this length of the telling part of the name
# words that many names share: "Riad Selma" is not almost "Riad Essalam", so these must be the same and don't count as length
SHARED = set(KIND_OF) | {"bab", "dar", "sidi", "lalla", "douar", "duwar", "derb", "ain", "zone", "9asr", "9sar", "ksar", "palais", "jnan", "aeroport", "matar"}
OTHER_NAMES = {"mohammed", "mohamed", "mohamad", "muhammad"}       # a person's name, not almost M'hamid


def sound(word):
    """One key for the spellings of a word: 9asr, qsar -> k..., lfna = fnaa, koutoubia = kotobia."""
    w = word.replace("5", "kh").replace("9", "k").replace("7", "h").replace("dj", "j").replace("ph", "f")
    w = re.sub(r"[23]", "", w) if re.search("[a-z]", w) else w
    w = re.sub(r"ou|oo|w|o", "u", w)
    w = re.sub(r"q|c(?!h)", "k", w)
    w = re.sub(r"[ye]", "i", w)
    w = re.sub(r"(\D)\1+", r"\1", w)
    return re.sub(r"^l(?=[^aiu\d])", "", w)             # the article, attached: "lfna", "lmassira"


def _key(words):
    return "".join(sound(w) for w in words if w not in ARTICLES)


def _numbers(words):
    return sorted(n for w in words for n in re.findall(r"^\d+$|(?<=[a-z]{4})\d$", w))


@lru_cache(maxsize=None)
def load_famous(path=FILE):
    """[{name, latin: {key: must be the whole text}, arabic: {..}, kinds, lat, lon}]; a missing file counts as empty."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{"name": r["name"], "kinds": set(r["kinds"].split()), "lat": float(r["lat"]), "lon": float(r["lon"]),
                 "latin": {_key(_norm(n).split()): n.startswith("=") for n in r["other_names"].split(";")},
                 "near": tuple(_norm(n) for n in r["other_names"].split(";") if not n.startswith("=")),
                 "arabic": {_norm_ar(n): n.startswith("=") for n in r["arabic_names"].split(";")}}
                for r in csv.DictReader(f)]


def _windows(words):
    """(key of some words in a row, the words, the words around them)"""
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + 6) + 1):
            if words[i] not in ARTICLES:
                yield _key(words[i:j]), words[i:j], words[:i] + words[j:]


def find_famous(famous, texts):
    """The famous place that a text names in one of its usual spellings, or None when there is none or several."""
    found = []
    for text in texts:
        words, arabic = _norm(text).split(), _norm_ar(text)
        other_ar = OTHER_AR.search(arabic)
        for p in famous:
            for key, _, around in _windows(words):
                if key in p["latin"] and not set(around) & (STREETS | CARE) \
                        and {KIND_OF[w] for w in around if w in KIND_OF} <= p["kinds"] \
                        and (not p["latin"][key] or set(around) <= AROUND):
                    found.append((len(key), p))
            for name, alone in p["arabic"].items():
                m = re.search(rf"\b[وف]?[بل]?{re.escape(name)}\b", arabic) if name else None
                if m and (not other_ar or other_ar.start() >= m.start() and other_ar.end() <= m.end()) \
                        and (not alone or m.group() == arabic):
                    found.append((len(name), p))
        if found:                                       # the report's own words come before the model's spelling
            break
    top = max((n for n, _ in found), default=0)
    places = {p["name"]: p for n, p in found if n == top}
    return next(iter(places.values())) if len(places) == 1 else None


def _changes(a, b, most):
    """Letters to change, add, remove or swap to go from a to b; more than 'most' stops early."""
    if abs(len(a) - len(b)) > most:
        return most + 1
    before, row = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
            if before and i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                new[-1] = min(new[-1], before[j - 2] + 1)
        before, row = row, new
    return row[-1]


def _parts(words):
    """(shared words, telling part, number) of a name, each in the spelling-free form."""
    words = [w for w in words if w not in ARTICLES | DISTRICT_WORDS]
    return [sound(w) for w in words if w in SHARED], _key([w for w in words if w not in SHARED]), _numbers(words)


@lru_cache(maxsize=None)
def _spellings(names):
    return [parts for n in names for parts in [_parts(n.split())] if parts[1]]


def find_close(famous, districts, texts):
    """(place, is a district, words read that way) for the only place with almost this name; (None, False, reason or "")."""
    fits = {}
    for text in texts:
        for part in re.split(r"[,;()]", str(text)):
            words = _norm(part).split()
            if set(words) & (STREETS | CARE):
                continue
            for _, said, around in _windows(words):
                shared, telling, number = _parts(said)
                # "derb X", "école X": something else has that name
                if set(around) - AROUND - DISTRICT_WORDS or set(said) & OTHER_NAMES or not telling:
                    continue
                most = max((n for size, n in CHANGES if len(telling) >= size), default=0)
                for p in famous + districts:
                    for known in _spellings(p.get("near") or tuple(p["latin"])):
                        if known[0] != shared or known[2] != number:
                            continue
                        allowed = min(most, max((n for size, n in CHANGES if len(known[1]) >= size), default=0))
                        n = _changes(telling, known[1], allowed)
                        if n <= allowed and n < fits.get(p["name"], (9,))[0]:
                            fits[p["name"]] = (n, p, "near" not in p, " ".join(said))
    if not fits:
        return None, False, ""
    if len(fits) > 1 and not (exact := [f for f in fits.values() if f[0] == 0])[1:] and exact:
        fits = {"": exact[0]}                            # one is written exactly, the others only look like it
    if len(fits) > 1:
        return None, False, f"this can be {' or '.join(sorted(fits))}: ask which one"
    n, place, is_district, said = next(iter(fits.values()))
    return place, is_district, said if n else ""
