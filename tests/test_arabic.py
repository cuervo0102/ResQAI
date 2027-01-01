"""Arabic street and hospital names in field reports (no LLM)."""
import csv

import pandas as pd
import pytest

from tests.helpers import make_graph, make_ambulances, make_incidents
from tests.test_intake import hospitals_df
from simulation.resolve import NAMES_AR, _norm, _norm_ar, edge_name_index, resolve_hospital, resolve_road
from simulation.world import DATA
from agents.intake_agent import _event, apply_events, quoted, rule_based_parse

ROWS = {0: "Avenue Hassan II شارع الحسن الثاني",        # both scripts in one map name
        1: "طريق أوريكا",                                # Arabic only
        2: "Boulevard Allal El Fassi",                   # Latin only: Arabic comes from names_ar.csv
        3: "Boulevard Mohammed V شارع محمد الخامس",
        4: "Avenue du 11 Janvier شارع 11 يناير"}


def arabic_graph():
    G = make_graph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if u // 5 == v // 5:
            d["name"] = ROWS[u // 5]
    return G


@pytest.mark.parametrize("hint, row", [
    ("شارع الحسن الثاني", 0),
    ("شارع الحسن التاني", None),                         # misspelt: left to a human
    ("بشارع الحسن الثاني", 0),                           # attached particle
    ("شَارِع الحَسَن الثَّانِي", 0),                              # vowel marks
    ("طريق اوريكا", 1),                                  # no hamza
    ("الطريق مغلق في شارع علال الفاسي قرب السوق", 2),
    ("شارع محمد الخامس", 3),
    ("شارع محمد السادس", None),                          # one word away from محمد الخامس
    ("شارع ١١ يناير", 4),                                # Arabic-Indic digits
    ("Avenue Hassan II", 0),
    ("Avenue du 11 Janvier", 4),
])
def test_resolve_road(hint, row):
    G = arabic_graph()
    r = resolve_road(G, edge_name_index(G), hint)
    assert (r and r[1][0] // 5) == row


@pytest.mark.parametrize("hint, hid", [
    ("مستشفى ابن طفيل", "H1"), ("قرب المصحة", None), ("بمصحة توبقال", "H2"),
    ("كلينيك توبقال", "H2"), ("مستشفى الانطاكي", "H3"), ("شارع الأنطاكي", None),
])
def test_resolve_hospital(hint, hid):
    h = resolve_hospital(hospitals_df(), hint)
    assert (None if h is None else h["hospital_id"]) == hid


def test_two_arabic_closures_in_one_batch_are_not_duplicates():
    G = arabic_graph()
    events = [_event(type="road_closed", location_hint=h, confidence="high")
              for h in ("شارع الحسن الثاني", "طريق أوريكا", "شارع الحسن الثاني")]
    out = apply_events(events, G, hospitals_df(), make_ambulances(), [], make_incidents())
    assert len(out["closed"]) == 2
    assert ["duplicate" in u["reason"] for u in out["unresolved"]] == [True]


def test_rule_based_parse_arabic_report():
    G, amb, hosp = arabic_graph(), make_ambulances(), hospitals_df()
    text = "شارع الحسن الثاني مغلق بسبب الأنقاض. انهارت بناية قرب مصحة توبقال، 6 أشخاص محاصرين."
    events = rule_based_parse(text, G, hosp, amb)
    assert [e["type"] for e in events] == ["road_closed", "new_incident"]
    out = apply_events(events, G, hosp, amb, [], make_incidents())
    assert len(out["applied"]) == 2 and out["incidents"][-1]["people_affected"] == 6


def test_names_ar_file_matches_the_real_data():
    """Every entry names a real place, and no Arabic name points to two places."""
    with open(NAMES_AR, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    hospitals = pd.read_csv(DATA / "hospitals.csv")
    assert {r["map_name"] for r in rows if r["kind"] == "hospital"} == set(hospitals["name"])
    graphml = (DATA / "region.graphml").read_text(encoding="utf-8").replace("&apos;", "'")
    owner = {}
    for r in rows:
        if r["kind"] == "street":
            assert r["map_name"] in graphml, r["map_name"]
        for n in r["arabic_names"].split(";"):
            assert _norm_ar(n), r
            assert owner.setdefault((r["kind"], _norm_ar(n)), _norm(r["map_name"])) == _norm(r["map_name"])


@pytest.mark.parametrize("hint, latin, closed", [
    ("tri9 3lal lfassi", "Boulevard Allal El Fassi", 1),      # Darija in Latin letters: the model's spelling is on the map
    ("chari3 3allal lfassi", "Avenue Allal El Fassi", 1),     # the map says Boulevard
    ("chari3 3allal f Marrakech", "Avenue Allal El Fassi, Marrakech", 1),
    ("chari3 lfassi", "Rue El Fassi", 1),                     # only one street fits
    ("chari3 mohammed", "Avenue Mohammed VI", 0),             # the map only has Mohammed V
    ("lmdina", "Fassi", 0),                                   # not a street name
    ("tri9 dyal dar", "Rue Inconnue", 0),                     # not on the map: a human decides
])
def test_french_spelling_helps_only_when_it_is_a_map_name(hint, latin, closed):
    e = _event(type="road_closed", location_hint=hint, location_latin=latin, confidence="high")
    out = apply_events([e], arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents())
    assert len(out["closed"]) == closed
    assert out["outcomes"][0]["status"] == ("applied" if closed else "human")


def test_a_vague_clinic_is_not_guessed():
    e = _event(type="new_incident", location_hint="حدا الكلينيك", location_latin="Clinique", confidence="high")
    out = apply_events([e], arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents())
    assert out["applied"] == []


def test_quote_must_be_in_the_report():
    text = "شارع علال الفاسي\nمسدود. شكرا"
    assert quoted({"quote": "شارع علال الفاسي مسدود"}, text) and not quoted({"quote": "طريق أوريكا مسدود"}, text)


def test_missing_quote_is_replaced_by_the_sentence_that_names_the_place():
    text = "Salam. Tri9 Yacoub El Mansour msdouda! AMB-011 ma b9atch khdama."
    assert quoted({"quote": "", "location_hint": "Yacoub El Mansour"}, text) == "Tri9 Yacoub El Mansour msdouda!"
    assert quoted({"quote": "invented", "ambulance_id": "AMB-011"}, text) == "AMB-011 ma b9atch khdama."
    assert quoted({"location_hint": "Gueliz"}, text) == ""
