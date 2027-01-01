"""Reasons computed from the plan, and the check that keeps the AI to them (no LLM)."""
import pytest

from agents import explain_agent
from agents.explain_agent import explain, in_language, supported
from graph.workflow import run_pipeline
from simulation.fact_texts import TEXTS, write
from simulation.reasons import explain_plan
from simulation.routing import route
from simulation.schemas import Explanation
from tests.helpers import make_ambulances, make_graph, make_incidents, nid, road


def assignment(G, amb, iid, unit, node, closed=()):
    a = amb.set_index("ambulance_id").loc[unit]
    r = route(G, a["node"], node, closed)
    return {"incident_id": iid, "ambulance_id": unit, "from": a["hospital_name"], "minutes": r["minutes"], "route": r}


def reasons(closed=(), units=("AMB-004", "AMB-001", "AMB-002"), previous=(), amb=None):
    G, amb = make_graph(), make_ambulances() if amb is None else amb
    inc = [{**i, "priority": k} for k, i in enumerate(make_incidents(), 1)]
    plan = [assignment(G, amb, i["id"], u, i["node"], closed) for i, u in zip(inc, units) if u]
    return {r["incident_id"]: r for r in explain_plan(G, amb, inc, list(closed), plan, previous)}


def test_fastest_choice_names_the_next_hospital():
    r = reasons(units=("AMB-003", "AMB-001", "AMB-002"))["INC-002"]
    assert r["facts"] == ["AMB-001 from Hospital One is the fastest available choice, 4.0 min away.",
                          "The next hospital with an available ambulance, Hospital Three, is 4.0 min away."]


def test_closer_hospital_whose_ambulances_are_all_sent():
    amb = make_ambulances()
    amb.loc[amb["ambulance_id"].isin(["AMB-002", "AMB-004"]), "status"] = "unavailable"
    facts = " ".join(reasons(units=(None, "AMB-003", "AMB-001"), amb=amb)["INC-002"]["facts"])
    assert "Hospital One is closer, 4.0 min, but all its available ambulances are assigned: AMB-001 to INC-003" in facts
    assert "would save 4.0 min" in facts             # 8 + 2 minutes now, 4 + 2 after the exchange


def test_a_faster_free_ambulance_is_admitted():
    plan = [{"incident_id": "INC-002", "ambulance_id": "AMB-003"}]
    args = {"units": ("AMB-004", "AMB-003", None)}
    assert "AMB-001 from Hospital One is faster, 4.0 min, and is still free." in reasons(**args)["INC-002"]["facts"]
    assert "already on its way" in reasons(**args, previous=plan)["INC-002"]["facts"][-1]


def test_detour_and_uncovered_incidents():
    G = make_graph()
    closed = [road(G, nid(0, 1), nid(0, 2))]
    assert reasons(closed)["INC-003"]["facts"][1] == "Closed roads make the trip of AMB-002 longer: without them it would take 2.0 min."
    around = [road(G, n, nid(2, 2)) for n in (nid(1, 2), nid(3, 2), nid(2, 1), nid(2, 3))]
    assert reasons(around, units=(None, "AMB-001", "AMB-002"))["INC-001"]["status"] == "no_route"


FACTS = '{"people_affected": 12, "facts": ["AMB-001 from X is the fastest, 3.25 min. INC-002 has priority 1."]}'


@pytest.mark.parametrize("text, ok", [
    ("AMB-001 est la plus rapide : 3,25 min.", True),
    ("AMB-001 هي الأسرع، ٣٫٢٥ دقيقة، و12 شخص.", True),
    ("AMB-001 est à 4 min.", False),                     # another number
    ("AMB-002 arrive en 3.25 min.", False),              # another ambulance
    ("AMB-001 est la plus rapide.", False),              # minutes missing
    ("AMB-001 est plus rapide de 3.25 min.", False),     # a travel time told as a difference
    ("صيفطنا AMB-001 حيت هي أسرع وحدة بـ 3.25 دقيقة.", False),
    ("صيفطنا AMB-001 حيت هي أسرع وحدة، غادي توصل ف 3.25 دقيقة.", True),
    ("", False),
])
def test_ai_text_must_match_the_facts(text, ok):
    assert supported(text, FACTS, "AMB-001 3.25") is ok


def test_wrong_ai_text_falls_back_to_the_facts(monkeypatch):
    out = run_pipeline(make_graph(), make_ambulances(), make_incidents(), [], use_llm=False)
    a, b = out["reasons"][0], out["reasons"][1]

    class Fake:
        def invoke(self, prompt):
            assert write(a["coded"], "fr")[0] in prompt and a["facts"][0] not in prompt and "French" in prompt
            return Explanation(overview="Les 3 incidents ont une ambulance.", incidents=[
                {"incident_id": a["incident_id"], "text": f"{a['ambulance_id']} arrive en {a['minutes']} min."},
                {"incident_id": b["incident_id"], "text": f"{b['ambulance_id']} arrive en 99 min."}])
    monkeypatch.setattr("llm.get_structured_llm", lambda schema: Fake())
    got = explain(out, "fr")
    assert got["items"][a["incident_id"]] == f"{a['ambulance_id']} arrive en {a['minutes']} min."
    assert b["incident_id"] in got["rejected"] and len(got["rejected"]) == 2
    assert got["items"][b["incident_id"]] == " ".join(write(b["coded"], "fr"))       # still in French, not in English
    assert got["overview"] == "Les 3 incidents ont une ambulance."


AR_FACTS = "AMB-001 من Clinique Nakhil هي أسرع سيارة إسعاف متاحة، وتصل خلال 1.8 دقيقة."


@pytest.mark.parametrize("language, text, ok", [
    ("darija", "صيفطنا AMB-001 من Clinique Nakhil، كتوصل ف 1.8 min.", True),
    ("darija", "صيفطنا AMB-001 حيت هي أسرع وحدة، it arrives in 1.8 min.", False),          # mistakes seen with real models
    ("darija", "Clinique Nakhil بعيدة عليها بـ 1.8 min.", False),
    ("ar", "AMB-001 هي أسرع سيارة مجانية، وتصل خلال 1.8 دقيقة.", False),
    ("ar", "AMB-001 from Clinique Nakhil arrives in 1.8 min.", False),
    ("fr", "AMB-001 from Clinique Nakhil is the fastest, 1.8 min away.", False),
    ("fr", "AMB-001, de Clinique Nakhil, arrive en 1.8 min.", True),
    ("fr", "AMB-001 est une ambulance gratuite.", False),
])
def test_ai_text_must_be_in_the_language(language, text, ok):
    assert in_language(text, language, AR_FACTS) is ok


@pytest.mark.parametrize("language", ["fr", "ar", "darija"])
def test_computed_sentences_exist_in_every_language_and_pass_the_checks(language):
    assert set(TEXTS[language]) == set(TEXTS["en"])
    values = {"amb": "AMB-001", "home": "Clinique Nakhil", "min": "4.8", "inc": "INC-002", "k": 2, "n": 3, "ids": "INC-003",
              "sent": [{"amb": "AMB-002", "inc": "INC-004", "priority": 1}]}
    for key in set(TEXTS["en"]) - {"sent"}:
        fields = {f: v for f, v in values.items() if "{" + f + "}" in TEXTS["en"][key]}
        english, text = (" ".join(write([(key, fields)], lang)) for lang in ("en", language))
        assert supported(text, english, english) and in_language(text, language, "Clinique Nakhil"), (key, text)
