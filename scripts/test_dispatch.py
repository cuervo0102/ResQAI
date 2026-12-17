import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.baseline import baseline_dispatch
from simulation.validation import validate_plan

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
inc, closed = event["incidents"], event["closed_roads"]

plan = baseline_dispatch(G, ambulances, inc, closed)
print(f"{len(plan)} of {len(inc)} incidents covered")
for p in plan:
    print(p["incident_id"], p["ambulance_id"], p["from"], p["minutes"], "min")
print("Validation errors:", validate_plan(plan, ambulances, inc, closed))

bad = copy.deepcopy(plan)
if len(bad) >= 2:
    bad[1]["ambulance_id"] = bad[0]["ambulance_id"]
print("Broken plan errors:", validate_plan(bad, ambulances, inc, closed))