"""Small synthetic city (5x5 grid) so tests need no OpenStreetMap download and no LLM."""
import networkx as nx
import pandas as pd

N = 5


def nid(r, c):
    return r * N + c


def make_graph():
    G = nx.MultiDiGraph()
    for r in range(N):
        for c in range(N):
            G.add_node(nid(r, c), y=31.60 + r * 0.001, x=-8.00 + c * 0.001)
    for r in range(N):
        for c in range(N):
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < N and cc < N:
                    for a, b in ((nid(r, c), nid(rr, cc)), (nid(rr, cc), nid(r, c))):
                        G.add_edge(a, b, travel_time=60.0, length=100.0)
    return G


def make_ambulances():
    return pd.DataFrame([
        {"ambulance_id": "AMB-001", "home_hospital_id": "H1", "hospital_name": "Hospital One",
         "node": nid(0, 0), "status": "available"},
        {"ambulance_id": "AMB-002", "home_hospital_id": "H1", "hospital_name": "Hospital One",
         "node": nid(0, 0), "status": "available"},
        {"ambulance_id": "AMB-003", "home_hospital_id": "H2", "hospital_name": "Hospital Two",
         "node": nid(0, 4), "status": "available"},
        {"ambulance_id": "AMB-004", "home_hospital_id": "H3", "hospital_name": "Hospital Three",
         "node": nid(4, 4), "status": "available"},
    ])


def make_incidents():
    return [
        {"id": "INC-001", "node": nid(2, 2), "lat": 31.602, "lon": -7.998, "raw_damage": 0.7,
         "people_affected": 12, "report": "Building collapse"},
        {"id": "INC-002", "node": nid(4, 0), "lat": 31.604, "lon": -8.000, "raw_damage": 0.4,
         "people_affected": 5, "report": "Wall collapse"},
        {"id": "INC-003", "node": nid(0, 2), "lat": 31.600, "lon": -7.998, "raw_damage": 0.2,
         "people_affected": 2, "report": "Minor injuries"},
    ]


def road(G, a, b):
    return {"u": a, "v": b, "group": 1, "coords": []}
