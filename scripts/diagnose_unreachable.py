import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.routing import route

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)   
closed = event["closed_roads"]

target = next(i for i in event["incidents"] if i["id"] == "INC-007")
print("INC-007:", target["report"], "| damage", target["raw_damage"])

reach_open = any(route(G, n, target["node"], []) for n in hospitals["node"])
reach_closed = any(route(G, n, target["node"], closed) for n in hospitals["node"])
print("Reachable with all roads open:", reach_open)
print("Reachable with closed roads  :", reach_closed)