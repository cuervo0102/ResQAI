import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.baseline import baseline_dispatch
from simulation.validation import validate_plan
from simulation.routing import nearest_ambulances

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
inc, closed = event["incidents"], event["closed_roads"]

amb = ambulances.copy()
keep = amb[amb["status"] == "available"].head(3).index
amb.loc[~amb.index.isin(keep), "status"] = "unavailable"
plan = baseline_dispatch(G, amb, inc, closed)
served = sorted(p["incident_id"] for p in plan)
top3 = sorted(i["id"] for i in sorted(inc, key=lambda i: -i["raw_damage"])[:3])
print(f"Shortage: {len(plan)} of {len(inc)} covered (expected 3)")
print("Served the 3 most damaged incidents:", served == top3)
print("Errors:", validate_plan(plan, amb, inc, closed))

target = inc[0]
cut = [{"u": u, "v": v} for u, v in list(G.in_edges(target["node"])) + list(G.out_edges(target["node"]))]
all_closed = closed + cut
plan2 = baseline_dispatch(G, ambulances, inc, all_closed)
unreach = [i["id"] for i in inc if not nearest_ambulances(G, ambulances, i["node"], all_closed, k=1)]
print("\nUnreachable:", unreach)
print("Errors without escalation info:", validate_plan(plan2, ambulances, inc, all_closed))
print("Errors with unreachable_ids   :", validate_plan(plan2, ambulances, inc, all_closed, unreachable_ids=unreach))