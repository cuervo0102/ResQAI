import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.routing import nearest_ambulances

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())

event = generate_event(G, epicenter, magnitude=6.5)
print(f"{len(event['incidents'])} incidents, {len(event['closed_roads'])} closed roads")
for i in event["incidents"]:
    print(i["id"], i["raw_damage"], i["people_affected"], i["report"])

best = nearest_ambulances(G, ambulances, event["incidents"][0]["node"], event["closed_roads"])
for b in best:
    print(b["ambulance_id"], b["home"], b["minutes"], "min")