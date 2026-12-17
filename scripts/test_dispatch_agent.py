import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.baseline import baseline_dispatch, plan_metrics
from simulation.validation import validate_plan
from agents.assessment_agent import assess_incidents
from agents.dispatch_agent import llm_dispatch
from graph.workflow import find_unreachable

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
closed = event["closed_roads"]

inc, _ = assess_incidents(event["incidents"], G, ambulances, closed, use_llm=False)
unreach = find_unreachable(G, ambulances, inc, closed)
print("Unreachable:", unreach, "\n")

plan, note = llm_dispatch(G, ambulances, inc, closed, unreachable_ids=unreach, verbose=True)
print("\n", note, "\n")
for p in plan:
    print(p["incident_id"], p["ambulance_id"], p["from"], p["minutes"], "min")

print("\nValidation errors:", validate_plan(plan, ambulances, inc, closed, unreachable_ids=unreach))
base = baseline_dispatch(G, ambulances, inc, closed)
print("LLM agent :", plan_metrics(plan, inc))
print("Baseline  :", plan_metrics(base, inc))