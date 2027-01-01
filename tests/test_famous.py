"""Well-known places in any usual spelling, and names with a small mistake."""
import pytest

from agents.intake_agent import _event, apply_events
from simulation.districts import load_districts
from simulation.famous import find_close, find_famous, load_famous, sound
from simulation.resolve import _norm_ar
from tests.helpers import make_ambulances, make_incidents
from tests.test_arabic import arabic_graph
from tests.test_intake import hospitals_df

FNA = "Place Jemaa el-Fna"


def famous(*texts):
    place = find_famous(load_famous(), list(texts))
    return place["name"] if place else None


def close(text):
    place, _, why = find_close(load_famous(), load_districts(), [text])
    return place["name"] if place else why


def test_the_spelling_of_the_model_does_not_matter():
    for latin in ("Jemaa el-Fnaa", "Djemaa el-Fna", "Place Jemaa el-Fnaa", ""):
        out = apply_events([_event(type="new_incident", location_hint="jam3 lfna", location_latin=latin, people_affected=6)],
                           arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents(), landmarks=[])
        assert f"at {FNA} (6 people)" in out["applied"][0]


@pytest.mark.parametrize("name, texts", [
    (FNA, ["jama3 lfna", "jmaa lfna", "sa7at jam3 lfna", "Jamaa El Fena", "lfna", "ف جامع الفنا", "ساحة جامع الفناء"]),
    ("Mosquée de la Koutoubia", ["lkoutoubia", "jam3 lkotobia", "الكتبية"]),
    ("Palais Bahia", ["9asr lbahia", "qsar lbahia", "Palais de la Bahia", "قصر الباهية"]),
    ("Gare de Marrakech", ["la gare", "mahatta d lqitar", "Gare ferroviaire", "محطة القطار"]),
    ("Gare Routière", ["gare routiere", "ma7atat lkiran", "المحطة الطرقية"]),
    ("Aéroport Marrakech-Ménara", ["lmatar", "Aéroport", "مطار المنارة"]),
])
def test_usual_spellings(name, texts):
    assert [famous(t) for t in texts] == [name] * len(texts)


@pytest.mark.parametrize("text", ["Pharmacie Koutoubia", "rue Bahia", "Clinique Bahia", "Hôtel Bahia", "café de la gare",
                                  "école Jemaa el Fna", "شارع المامونية", "صيدلية الكتبية", "Jemaa", "جامع", ""])
def test_another_place_with_the_same_word_is_not_the_famous_one(text):
    assert famous(text) is None


@pytest.mark.parametrize("text, name", [("lmasera 2", "Massira 2"), ("masira 1", "Massira 1"), ("gilez", "Guéliz"),
                                        ("sidi ganem", "Sidi Ghanem"), ("lmehamid", "M'hamid"), ("hivrnage", "Hivernage")])
def test_a_close_spelling_is_accepted(text, name):
    assert close(text) == name


@pytest.mark.parametrize("text", ["Massira 4", "lmasera 12", "Riad Selma", "Bab Aylan", "Targa", "Hay Salam", "Nahda", "Casablanca",
                                  "Hay Mohammed", "école Masira 2", "rue Gilez", "Derb Dabachi", "sidi", "nass"])
def test_nothing_is_guessed(text):
    assert close(text) == ""


def test_two_close_names_go_to_a_human():
    two = [{**load_districts()[0], "name": n, "latin": [n.lower()], "also": ""} for n in ("Maslama", "Maslaha")]
    place, _, why = find_close([], two, ["maslapa"])
    assert place is None and why == "this can be Maslaha or Maslama: ask which one"


def test_the_report_says_which_word_was_read():
    place = {**load_districts()[0], "name": "Guéliz", "latin": ["gueliz"], "also": "", "lat": 31.63, "lon": -8.0}
    out = apply_events([_event(type="new_incident", location_hint="gilez")], arabic_graph(), hospitals_df(), make_ambulances(),
                       [], make_incidents(), landmarks=[], districts=[place])
    assert 'The report says "gilez", read as Guéliz: confirm the place' in (out["applied"] or [out["unresolved"]])[0]


def place(hint, latin="", people=2):
    near = [{**d, "lat": 31.63, "lon": -8.0} if d["name"] in ("Massira", "Massira 2", "Médina", "Guéliz") else d for d in load_districts()]
    out = apply_events([_event(type="new_incident", location_hint=hint, location_latin=latin, people_affected=people)],
                       arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents(), landmarks=[], districts=near)
    return out["applied"][0] if out["applied"] else out["unresolved"][0]["reason"]


@pytest.mark.parametrize("hint, latin", [("lmassira 2 u jam3 lfna", "Massira 2, Jemaa el-Fnaa"), ("Gilez et devant la gare", ""),
                                         ("jam3 lfna w lkotobia", ""), ("جامع الفنا و محطة القطار", ""), ("Koutoubia, aéroport", "")])
def test_two_places_in_one_event_go_to_a_human(hint, latin):
    assert place(hint, latin).startswith("the report names several places (")


def test_a_place_with_its_district_is_one_place():
    assert f"at {FNA}" in place("jam3 lfna, Médina", "Place Jemaa el-Fna, Médina")
    assert "at Jardins de la Ménara" in place("jardin Menara")


def test_a_district_number_that_does_not_exist_goes_to_a_human():
    assert place("lmassira 7", "Al Massira 7") == "there is no Massira 7 on the map: ask which one"
    assert "in Massira 2" in place("lmassira 2", "Al Massira 2")


def test_an_assumed_number_of_people_is_said():
    assert "(3 people, assumed: the report gives no number)" in place("lfna", people=0)


def test_the_file_is_clean():
    rows = load_famous()
    assert len({p["name"] for p in rows}) == len(rows) >= 16
    for p in rows:
        assert 31.55 < p["lat"] < 31.70 and -8.10 < p["lon"] < -7.90 and p["latin"] and "" not in p["latin"]
        assert all(_norm_ar(n) == n for n in p["arabic"])
    assert sound("lfna") == sound("fnaa") and sound("lkotobia") == sound("koutoubia")
