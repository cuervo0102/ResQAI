"""A landmark named in a report beats its street, and nothing is guessed (no LLM, no map download)."""
import pytest

from agents.intake_agent import _event, apply_events
from simulation.landmarks import find_landmark, load_landmarks
from simulation.resolve import edge_name_index
from tests.helpers import make_ambulances, make_incidents
from tests.test_arabic import arabic_graph
from tests.test_intake import hospitals_df

CSV = """name,name_fr,name_en,name_ar,kind,lat,lon
Lycée Victor Hugo,,,ثانوية فيكتور هوغو,school,31.60205,-7.9968
Lycée Victor Hugo,,,,school,31.60210,-7.9967
Pharmacie Victor Hugo,,,,pharmacy,31.60400,-7.9999
Koutoubia,Mosquée Koutoubia,,مسجد الكتبية,mosque,31.60105,-7.9990
Marrakech,,,,station,31.60300,-7.9960
Toubkal,,,,food,31.60300,-7.9990
Stade El-Harti,,,,stadium,31.60200,-7.9990
Harti,,,,hotel,31.60400,-7.9960
Carré d'Eden,,,,market,31.60305,-7.9980
Faculté des Sciences et Techniques (FSTG),,,,university,31.60100,-7.9962
Lycée Qualifiant Mohamed V,,,,school,31.60390,-7.9990
Banque Populaire,,,,bank,31.60005,-7.9990
Banque Populaire,,,,bank,31.60405,-7.9970
"""


@pytest.fixture(scope="module")
def places(tmp_path_factory):
    f = tmp_path_factory.mktemp("d") / "landmarks.csv"
    f.write_text(CSV, encoding="utf-8")
    return load_landmarks(f)


def report(places, hint, latin=""):
    e = _event(type="new_incident", location_hint=hint, location_latin=latin, people_affected=1, confidence="high")
    out = apply_events([e], arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents(), landmarks=places)
    return (out["incidents"][-1] if out["applied"] else None), out["outcomes"][0]["text"]


@pytest.mark.parametrize("hint, latin, lat", [
    ("lycee Victor Hugo tri9 Hassan II", "Lycée Victor Hugo, Avenue Hassan II", 31.602),   # the school, not the street
    ("wst lycee Victor Hugo", "", 31.602),
    ("ثانوية فيكتور هوغو", "", 31.602),
    ("7da jam3 lkoutoubia", "Mosquée Koutoubia", 31.601),
    ("قرب مسجد الكتبية", "", 31.601),
    ("Avenue Hassan II, Mosquée Koutoubia, Marrakech", "", 31.601),
    ("la gare", "Gare de Marrakech", 31.603),
    ("carre eden", "Carré Eden", 31.60305),
    ("faculte des sciences et techniques tri9 Hassan II", "Faculté des Sciences et Techniques, Avenue Hassan II", 31.601),
    ("7na f FSTG", "FSTG", 31.601),
    ("lycee Mohammed V", "", 31.6039),
    ("stade el harti", "Stade El Harti", 31.602),                                           # not the hotel Harti
    ("Banque Populaire, Avenue Hassan II", "", 31.600),                                     # the street decides
])
def test_incident_is_placed_at_the_landmark(places, hint, latin, lat):
    inc, text = report(places, hint, latin)
    assert inc and abs(inc["lat"] - lat) < 0.0002 and " at " in text and "(1 person)" in text


def test_a_street_is_not_the_school_of_the_same_name(places):
    inc, text = report(places, "Boulevard Mohammed V")
    assert inc and "near boulevard mohammed v" in text


def test_the_city_name_and_one_word_names_are_not_landmarks(places):
    assert "near boulevard mohammed v" in report(places, "Boulevard Mohammed V, Marrakech")[1]
    assert report(places, "lycee Ibn Abbad Marrakech") == (None, "this place is not on the map")
    assert "at Gare Routière" in report(places, "gare routiere", "Gare routière de Marrakech")[1]       # not the train station
    assert report(places, "7da Toubkal") == (None, "location not found on the map")     # clinic or restaurant?


def test_two_places_with_one_name_go_to_a_human(places):
    assert report(places, "Banque Populaire") == (None, "several places on the map are called Banque Populaire")


def test_unknown_landmark_is_said_and_never_taken_for_a_hospital(places):
    inc, text = report(places, "lycee Zaytoun, Avenue Hassan II")
    assert inc and "near avenue hassan ii" in text and "confirm where exactly" in text
    assert report(places, "Ecole Ibn Tofail") == (None, "this place is not on the map")
    places = places + [{"name": "Riad Antaki", "kind": "hotel", "latin": ["riad antaki"], "alone": set(), "arabic": [], "lat": 31.6, "lon": -8}]
    assert "near Hôpital El Antaki" in report(places, "Hopital El Antaki")[1]
    assert "Ibn Tofa" in report(places, "Hopital Ibn Tofail")[1]


def test_a_street_far_from_the_place_is_pointed_out(places):
    inc, text = report([{**p, "lat": 31.61} for p in places if p["kind"] == "mosque"], "Mosquée Koutoubia, Avenue Hassan II")
    assert inc and "also says avenue hassan ii, which is 1.1 km from there" in text


def test_short_names_of_the_real_file():
    from simulation.landmarks import FILE
    extra = load_landmarks(FILE.with_name("landmarks_extra.csv"))
    def at(text):
        place, _ = find_landmark(extra, edge_name_index(arabic_graph()), arabic_graph(), [text])
        return place and place["name"]
    assert at("Faculté des sciences et techniques") == at("fac FST") == at("kaynin f FST") == "Faculté des Sciences et Techniques"
    assert at("faculté des sciences") == "Faculté des Sciences Semlalia"
    assert at("fac de droit") == at("faculté des sciences juridiques") == "Faculté de Droit"
    assert at("lkoutoubia") is None and at("Koutoubia") == "Mosquée de la Koutoubia"
