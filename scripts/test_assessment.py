import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from agents.assessment_agent import assess_incidents, rule_based_assessment

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
inc, closed = event["incidents"], event["closed_roads"]

assessed, source = assess_incidents(inc, G, ambulances, closed, use_llm=True)
print(f"Source: {source}   (llm = the model answered, fallback = it failed)\n")

rules = {r["id"]: r for r in rule_based_assessment(inc)}
print(f"{'id':8} {'dmg':>5} {'ppl':>4} | {'LLM sev':8} {'LLM pri':>7} | {'rule sev':8} {'rule pri':>8}")
for i in assessed:
    r = rules[i["id"]]
    print(f"{i['id']:8} {i['raw_damage']:>5} {i['people_affected']:>4} | "
          f"{i['severity']:8} {i['priority']:>7} | {r['severity']:8} {r['priority']:>8}")

print("\nRationales:")
for i in assessed:
    print(f"  {i['id']}: {i['rationale']}")