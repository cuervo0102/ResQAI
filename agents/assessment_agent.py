import json
from simulation.routing import nearest_ambulances

PROMPT = """You are the Assessment Agent in an educational earthquake-response SIMULATION.
All data is fictional and this is NOT real medical triage.

Label every incident using this rubric:
- high: raw_damage >= 0.5, or people trapped
- medium: raw_damage between 0.3 and 0.5
- low: raw_damage < 0.3

Return exactly one entry per incident id below, each with a one-sentence rationale.

Incidents:
{incidents}
"""


LEVEL = {"high": 0, "medium": 1, "low": 2}


def _rank(incidents, items):
    """Adds the priority (1 = most urgent): severity first, then more people, then more damage.
    The severity is a judgement, made by the LLM or the rules; sorting is exact, so code does it."""
    by_id = {i["id"]: i for i in incidents}

    def urgency(x):
        i = by_id[x["id"]]
        return LEVEL[x["severity"]], -i["people_affected"], -i["raw_damage"], x["id"]

    return [{**x, "priority": p} for p, x in enumerate(sorted(items, key=urgency), 1)]


def rule_based_assessment(incidents):
    """Deterministic fallback; also the baseline's view of the incidents."""
    return _rank(incidents, [{
        "id": i["id"],
        "severity": "high" if i["raw_damage"] >= 0.5 else "medium" if i["raw_damage"] >= 0.3 else "low",
        "rationale": "Rule-based: derived from the raw damage score.",
    } for i in incidents])


def _merge(incidents, items):
    by_id = {x["id"]: x for x in items}
    merged = []
    for i in incidents:
        a = by_id[i["id"]]
        merged.append({**i, "severity": a["severity"], "priority": a["priority"],
                       "rationale": a["rationale"]})
    return sorted(merged, key=lambda i: i["priority"])


def assess_incidents(incidents, G, ambulances, closed_roads, use_llm=True, max_tries=2):
    """Returns (assessed incidents sorted by priority, source): llm | fallback | rules | cached."""
    if not incidents:
        return [], "empty"
    if all("priority" in i and "severity" in i for i in incidents):
        return sorted(incidents, key=lambda i: i["priority"]), "cached"   

    if not use_llm:
        return _merge(incidents, rule_based_assessment(incidents)), "rules"

    enriched = []
    for i in incidents:
        near = nearest_ambulances(G, ambulances, i["node"], closed_roads, k=1)
        enriched.append({"id": i["id"], "report": i["report"],
                         "people_affected": i["people_affected"], "raw_damage": i["raw_damage"],
                         "nearest_ambulance_minutes": near[0]["minutes"] if near else None})
    expected = {i["id"] for i in incidents}

    try:
        from llm import get_structured_llm
        from simulation.schemas import Assessment
        chain = get_structured_llm(Assessment)
    except Exception as e:
        print(f"[assessment] LLM unavailable: {type(e).__name__}: {e}")
        return _merge(incidents, rule_based_assessment(incidents)), "fallback"

    for attempt in range(1, max_tries + 1):
        try:
            res = chain.invoke(PROMPT.format(incidents=json.dumps(enriched, ensure_ascii=False, indent=1)))
            items = [x.model_dump() for x in res.incidents]
            ids = [x["id"] for x in items]
            if set(ids) == expected and len(ids) == len(expected):
                return _merge(incidents, _rank(incidents, items)), "llm"
            print(f"[assessment] attempt {attempt}: wrong incident ids returned")
        except Exception as e:
            print(f"[assessment] attempt {attempt} failed: {type(e).__name__}: {e}")

    return _merge(incidents, rule_based_assessment(incidents)), "fallback"
