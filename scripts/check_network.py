import osmnx as ox
import networkx as nx
import pandas as pd
from paths import DATA_DIR

G = ox.load_graphml(DATA_DIR / "region.graphml")
h = pd.read_csv(DATA_DIR / "hospitals.csv")

nodes, dists = ox.distance.nearest_nodes(G, h["lon"].values, h["lat"].values, return_dist=True)
h["node"] = nodes
h["snap_m"] = dists.round(0)

print(h[["hospital_id", "name", "snap_m"]].to_string(index=False))

far = h[h["snap_m"] > 1500]
print(f"\nHospitals more than 1.5 km from the road network: {len(far)}")
print(far[["hospital_id", "name", "snap_m"]].to_string(index=False))

ok = h[h["snap_m"] <= 1500].reset_index(drop=True)
if len(ok) >= 2:
    a, b = ok.iloc[0], ok.iloc[1]
    path = nx.shortest_path(G, a["node"], b["node"], weight="travel_time")
    minutes = nx.path_weight(G, path, "travel_time") / 60
    print(f"\nRoute {a['name']} -> {b['name']}: {minutes:.1f} min, {len(path)} nodes")