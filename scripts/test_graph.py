import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.events import close_road_on_route, diff_plans
from graph.workflow import run_pipeline

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)

out = run_pipeline(G, ambulances, event["incidents"], event["closed_roads"], use_llm=False)
print("\n".join(out["log"]))
print("\n" + out["report"])

road = close_road_on_route(G, out["assignments"][0]["route"], group="event-1",
                           closed_roads=event["closed_roads"])
closed2 = event["closed_roads"] + [road]
out2 = run_pipeline(G, ambulances, out["incidents"], closed2, use_llm=False)
print("\n--- after the road closure ---")
print("\n".join(out2["log"]))
print("\n" + out2["report"])
for d in diff_plans(out["assignments"], out2["assignments"]):
    print("  ", d["incident"], d["change"], "|", d["before"], "->", d["after"])