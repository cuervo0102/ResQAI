"""Explanation Agent: says why each ambulance was sent, in the coordinator's language. One model call per plan.

The reasons come from simulation/reasons.py, already written in that language. The model only makes them flow, and code
checks the ids, the numbers and the language of its text. A text that fails is replaced by the computed sentences.
"""
import json
import re
import unicodedata

from simulation.fact_texts import write

LANGUAGES = {"en": "English", "fr": "French", "ar": "Modern Standard Arabic",
             "darija": "Moroccan Darija, written in Arabic script, the way people speak in Marrakech"}

PROMPT = """You are the Explanation Agent in an educational earthquake-response SIMULATION (fictional data).
The facts below are already written in {language}. For a rescue coordinator with no technical background, join the
facts of each incident into one to three short, natural sentences in the same language.

- Keep every fact and its exact meaning, above all which option is faster or slower.
- Write in {language} only. Keep nothing in another language, except hospital names and ids.
- Copy ids (INC-001, AMB-001), numbers and hospital names exactly as written, with digits 0-9.
- Minutes are travel times, never a difference between two ambulances.
- "Available" means ready to leave. It is never about money.
- Add no advice, no guess and no number.

overview: two short sentences that sum up the whole plan, using only the overview facts.
incidents: exactly one entry per incident id.

Overview facts: {overview}
Incidents: {incidents}
"""

# "Faster by 4.1 min" turns a travel time into a difference. No fact ever says that, so such a text is wrong.
FASTER_BY = re.compile(r"(?:\u0623\u0633\u0631\u0639|\u0627\u0633\u0631\u0639|\u0623\u0642\u0631\u0628|\u0627\u0642\u0631\u0628)[^.\d]{0,12}"
                       r"\u0628\u0640?\s*\d|(?:plus rapide|plus proche|plus loin) de \d|(?:faster|closer) by \d")
WITH_NUMBER = re.compile(r"\b(?:\u0628\u0640?|by)\s*\d")          # Arabic "away by 4.8 min" reads like a difference too
FREE_OF_CHARGE = re.compile(r"\u0645\u062c\u0627\u0646|gratuit|\u0641\u0627\u0628\u0648\u0631", re.I)
ENGLISH = {"the", "is", "from", "it", "in", "and", "arrives", "away", "with", "available", "fastest", "of", "to", "this", "was"}
ID = re.compile(r"(?:[A-Z]-)?(?:INC|AMB)-\d+")


def _plain(text):
    """Western digits and a decimal point, whatever the script: "٣٫٢" and "3,2" become "3.2"."""
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)
    return re.sub(r"(?<=\d)[,٫](?=\d)", ".", text)


def _ids_and_numbers(text):
    text = _plain(text)
    return set(ID.findall(text)), {float(n) for n in re.findall(r"\d+(?:\.\d+)?", ID.sub(" ", text))}


def supported(text, facts, must=""):
    """True if every id and number of a text is in the facts, and those in 'must' are all there."""
    ids, numbers = _ids_and_numbers(text)
    ok_ids, ok_numbers = _ids_and_numbers(facts)
    must_ids, must_numbers = _ids_and_numbers(must)
    return bool(text.strip()) and not FASTER_BY.search(_plain(text)) and must_ids <= ids <= ok_ids and must_numbers <= numbers <= ok_numbers


def in_language(text, language, facts):
    """True if a text has no word of another language, apart from the names that are in the facts."""
    if FREE_OF_CHARGE.search(text):
        return False
    words = set(re.findall(r"[a-z\u00e0-\u00ff']+", ID.sub(" ", text).lower()))
    known = set(re.findall(r"[a-z\u00e0-\u00ff']+", ID.sub(" ", facts).lower()))
    if language in ("ar", "darija"):
        arabic = re.search(r"[\u0621-\u064a]{2}", text)
        return bool(arabic) and words <= known | {"min"} and not WITH_NUMBER.search(_plain(text))
    return language != "fr" or not (words - known) & ENGLISH


def overview_facts(out, language="en"):
    n, k = len(out["incidents"]), len(out["assignments"])
    facts = [("covered", {"k": k, "n": n})]
    if k:
        facts.append(("total", {"min": out["metrics"]["total_minutes"]}))
    for status, key in (("no_route", "without_route"), ("no_ambulance", "without_ambulance")):
        ids = [r["incident_id"] for r in out["reasons"] if r["status"] == status]
        if ids:
            facts.append((key, {"ids": ", ".join(ids)}))
    return " ".join(write(facts, language))


def explain(out, language):
    """Returns {language, overview, items: {incident id: text}, rejected: [ids]}. Raises if the model is unreachable.
    A rejected text is replaced by the computed sentences, in the same language."""
    from llm import get_structured_llm
    from simulation.schemas import Explanation
    overview = overview_facts(out, language)
    given = {r["incident_id"]: " ".join(write(r["coded"], language)) for r in out["reasons"]}
    res = get_structured_llm(Explanation).invoke(PROMPT.format(
        language=LANGUAGES[language], overview=overview,
        incidents=json.dumps([{"id": iid, "facts": f} for iid, f in given.items()], ensure_ascii=False, indent=1)))

    def ok(text, facts, must=""):
        return supported(text, facts, must) and in_language(text, language, facts)

    texts = {x.incident_id: x.text.strip() for x in res.incidents}
    items, rejected = {}, []
    for r in out["reasons"]:
        iid = r["incident_id"]
        must = f"{r['ambulance_id']} {r['minutes']:.1f}" if r["ambulance_id"] else ""
        if ok(texts.get(iid, ""), f"{iid} {given[iid]}", must):
            items[iid] = texts[iid]
        else:
            items[iid] = given[iid]
            rejected.append(iid)
    return {"language": language, "items": items, "rejected": rejected,
            "overview": res.overview.strip() if ok(res.overview, overview) else overview}
