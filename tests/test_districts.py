"""A district is the last resort: anything more precise wins, and the result asks where exactly (no LLM)."""
import pytest

from agents.intake_agent import _event, apply_events
from simulation.districts import FILE, find_district, load_districts
from simulation.landmarks import load_landmarks
from tests.helpers import make_ambulances, make_incidents
from tests.test_arabic import arabic_graph
from tests.test_intake import hospitals_df

LAT, LON = 31.6020, -7.9980


@pytest.fixture(scope="module")
def districts():
    """The real names, moved onto the small test map; Massira stays far from every road."""
    return [d if d["name"] == "Massira" else {**d, "lat": LAT, "lon": LON} for d in load_districts()]


def report(districts, hint, latin="", landmarks=(), **kw):
    e = _event(type="new_incident", location_hint=hint, location_latin=latin, people_affected=1, confidence="high", **kw)
    out = apply_events([e], arabic_graph(), hospitals_df(), make_ambulances(), [], make_incidents(),
                       landmarks=list(landmarks), districts=districts)
    return (out["incidents"][-1] if out["applied"] else None), out["outcomes"][0]["text"]


@pytest.mark.parametrize("hint, latin, name", [
    ("Annakhil", "Annakhil", "Annakhil"), ("Nakhil", "", "Annakhil"), ("حي النخيل", "", "Annakhil"),
    ("f gueliz", "Guéliz", "Guéliz"), ("كليز", "", "Guéliz"), ("la médina, Marrakech", "", "Médina"),
    ("Sidi Youssef Ben Ali", "", "Sidi Youssef Ben Ali"), ("quartier Menara", "", "Ménara"), ("حي المنارة", "", "Ménara"),
])
def test_a_district_is_placed_at_its_centre_and_says_so(districts, hint, latin, name):
    inc, text = report(districts, hint, latin)
    assert inc and inc["lat"] == LAT and f" in {name} (1 person)" in text and "confirm where exactly" in text


def test_a_more_precise_place_wins(districts):
    assert "near avenue hassan ii" in report(districts, "Avenue Hassan II, Guéliz")[1]
    assert "near Hôpital El Antaki" in report(districts, "Hôpital El Antaki, Médina")[1]
    extra = load_landmarks(FILE.with_name("landmarks_extra.csv"))
    for hint in ("jardin Menara", "jnan menara", "jardins de la Ménara", "حدائق المنارة"):
        assert " at Jardins de la Ménara" in report(districts, hint, landmarks=extra)[1]
    assert " at Aéroport Marrakech-Ménara" in report(districts, "aeroport Menara", landmarks=extra)[1]


def test_a_place_missing_from_the_map_falls_back_to_its_district(districts):
    for hint in ("lycee Zaytoun, Guéliz", "Rue Inconnue, Guéliz"):
        inc, text = report(districts, hint)
        assert inc and " in Guéliz" in text and "itself is not on the map" in text


def test_an_unclear_district_goes_to_a_human(districts):
    extra = load_landmarks(FILE.with_name("landmarks_extra.csv"))
    for hint in ("Menara", "7da lmenara", "المنارة"):
        inc, text = report(districts, hint, landmarks=extra)
        assert inc is None and "Ménara can be the district, the gardens, the mall or the airport" in text
    assert report(districts, "Guéliz, Médina") == (None, "several districts are named: Guéliz, Médina")
    assert report(districts, "Massira") == (None, "the district Massira is outside the roads of this map")
    assert find_district(districts, ["avenue de la Ménara"]) == (None, "")


def test_a_district_beyond_the_roads_says_that_the_drive_is_longer(districts):
    west = [{**d, "lon": LON - 0.03} for d in districts if d["name"] == "Azli"]
    inc, text = report(west, "Azli")
    assert inc and " in Azli" in text and "km are not on the road map" in text


def test_every_name_of_the_file_finds_its_own_district():
    districts = load_districts()
    assert len({d["name"] for d in districts}) == len(districts) > 80
    for d in districts:
        for name in d["latin"] + d["arabic"]:
            found, why = find_district(districts, [f"quartier {name}" if name.isascii() else f"حي {name}"])
            assert found is d, (name, why)


def test_a_district_called_riad_is_not_an_unknown_hotel(districts):
    text = report(districts, "Riad Laarous")[1]
    assert " in Riad Laarous" in text and "itself is not on the map" not in text
