import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event, haversine_km
from simulation.routing import nearest_ambulances

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)

for inc in event["incidents"][:3]:
    best = nearest_ambulances(G, ambulances, inc["node"], event["closed_roads"], k=1)
    if not best:
        print(inc["id"], "no route")
        continue
    pts = best[0]["route"]["coords"]
    gaps = [haversine_km(*a, *b) * 1000 for a, b in zip(pts[:-1], pts[1:])]
    print(f"{inc['id']}: {len(pts)} points, largest jump {max(gaps):.0f} m")

groups = {}
for c in event["closed_roads"]:
    groups.setdefault(c.get("group"), []).append(c)
print(f"{len(event['closed_roads'])} closed pieces in {len(groups)} stretches")
print("Stretches with more than one piece:", sum(len(v) > 1 for v in groups.values()))