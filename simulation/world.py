from pathlib import Path
import osmnx as ox
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_world():
    G = ox.load_graphml(DATA / "region.graphml")
    G = ox.truncate.largest_component(G, strongly=True)
    hospitals = pd.read_csv(DATA / "hospitals.csv")
    ambulances = pd.read_csv(DATA / "ambulances.csv")

    hospitals["node"] = ox.distance.nearest_nodes(
        G, hospitals["lon"].values, hospitals["lat"].values
    )

    ambulances = ambulances.merge(
        hospitals[["hospital_id", "name", "node"]].rename(
            columns={"hospital_id": "home_hospital_id", "name": "hospital_name"}
        ),
        on="home_hospital_id",
    )
    return G, hospitals, ambulances