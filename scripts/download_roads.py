import time
import osmnx as ox
from paths import DATA_DIR

CENTER = (31.6295, -7.9811)     
RADIUS_M = 6000                 
ROAD_FILTER = '["highway"~"motorway|trunk|primary|secondary|tertiary"]'

ox.settings.use_cache = True
ox.settings.requests_timeout = 300

SERVERS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
]

G = None
for attempt in range(1, 9):
    ox.settings.overpass_url = SERVERS[(attempt - 1) % len(SERVERS)]
    try:
        print(f"Attempt {attempt} using {ox.settings.overpass_url} ...")
        G = ox.graph_from_point(
            CENTER, dist=RADIUS_M, network_type="drive",
            custom_filter=ROAD_FILTER,
        )
        break
    except Exception as e:
        print(f"  Failed: {type(e).__name__}. Waiting 30 seconds...")
        time.sleep(30)

if G is None:
    raise SystemExit("All attempts failed. See the fallback options below.")

G = ox.add_edge_speeds(G)
G = ox.add_edge_travel_times(G)
ox.save_graphml(G, DATA_DIR / "region.graphml")
print(f"Saved graph: {len(G.nodes)} nodes, {len(G.edges)} edges")