"""Every line drawn on the map must be continuous, and routes sharing a street must all stay visible."""
from ui.map_lines import assign_lanes, closed_stretches, full_route, shared_runs

A, B, C, D = (31.60, -8.00), (31.61, -8.00), (31.62, -8.00), (31.63, -8.00)


def test_full_route_reaches_hospital_and_incident_without_repeats():
    assert full_route([B, C], hospital=A, incident=D) == [A, B, C, D]
    assert full_route([B, C], hospital=A, incident=C) == [A, B, C]


def test_closed_stretch_is_joined_only_where_pieces_touch():
    pieces = [{"group": 1, "coords": [A, B]}, {"group": 1, "coords": [B, C]}, {"group": 2, "coords": [C, D]}]
    assert closed_stretches(pieces) == [(1, [A, B, C]), (2, [C, D])]
    gap = [{"group": 1, "coords": [A, B]}, {"group": 1, "coords": [C, D]}]
    assert closed_stretches(gap) == [(1, [A, B]), (1, [C, D])]


def test_routes_sharing_a_street_get_different_lanes():
    lines = [{"points": [A, B, C], "color": "x"}, {"points": [D, C, B], "color": "y"},
             {"points": [A, D], "color": "z"}]
    lanes = assign_lanes(lines)
    assert lanes[0] != lanes[1]          # same street, driven in opposite directions
    assert lanes[2] == 0


def test_only_the_shared_part_of_a_route_is_widened():
    lines = [{"points": [A, B, C, D], "color": "x"}, {"points": [B, C], "color": "y"}]
    lanes = assign_lanes(lines)
    runs = [shared_runs(k, lines, lanes) for k in (0, 1)]
    assert sorted(runs, key=len) == [[], [[B, C]]]
