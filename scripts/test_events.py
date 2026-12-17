import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.baseline import baseline_dispatch, plan_metrics
from simulation.validation import validate_plan
from simulation.routing import nearest_ambulances
from simulation.events import close_road_on_route, set_unavailable, diff_plans

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
inc, closed = event["incidents"], event["closed_roads"]

plan = baseline_dispatch(G, ambulances, inc, closed)
print("Initial plan:", plan_metrics(plan, inc))

longest = max(plan, key=lambda p: p["minutes"])
road = close_road_on_route(G, longest["route"], group="event-1")
closed2 = closed + [road]
unreach = [i["id"] for i in inc if not nearest_ambulances(G, ambulances, i["node"], closed2, k=1)]
plan2 = baseline_dispatch(G, ambulances, inc, closed2)
print(f"\nEvent 1: road closed on the route of {longest['incident_id']}")
print("Unreachable now:", unreach)
print("Errors:", validate_plan(plan2, ambulances, inc, closed2, unreachable_ids=unreach))
print("Metrics:", plan_metrics(plan2, inc))
for d in diff_plans(plan, plan2):
    print("  ", d["incident"], d["change"], "|", d["before"], "->", d["after"])

amb2 = set_unavailable(ambulances, plan2[0]["ambulance_id"])
plan3 = baseline_dispatch(G, amb2, inc, closed2)
print(f"\nEvent 2: {plan2[0]['ambulance_id']} out of service")
print("Errors:", validate_plan(plan3, amb2, inc, closed2, unreachable_ids=unreach))
for d in diff_plans(plan2, plan3):
    print("  ", d["incident"], d["change"], "|", d["before"], "->", d["after"])