import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.events import close_road_on_route, diff_plans
from graph.workflow import run_pipeline

G, hospitals, ambulances = load_world()
epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())
event = generate_event(G, epicenter, magnitude=6.5)
closed = event["closed_roads"]


def show(title, out, secs):
    print(f"\n===== {title} ({secs:.0f} s) =====")
    print("\n".join(out["log"]))
    print("\n" + out["report"])
    print("Metrics:", out["metrics"], "| baseline:", out["baseline_metrics"])


t = time.time()
out = run_pipeline(G, ambulances, event["incidents"], closed, use_llm=True)
show("1. Normal run", out, time.time() - t)

road = close_road_on_route(G, out["assignments"][0]["route"], group="event-1", closed_roads=closed)
t = time.time()
out2 = run_pipeline(G, ambulances, out["incidents"], closed + [road], use_llm=True)
show("2. After a road closure", out2, time.time() - t)
for d in diff_plans(out["assignments"], out2["assignments"]):
    print("  ", d["incident"], d["change"], f"({d['detail']})", "|", d["before"], "->", d["after"])

amb3 = ambulances.copy()
keep = amb3[amb3["status"] == "available"].head(3).index
amb3.loc[~amb3.index.isin(keep), "status"] = "unavailable"
t = time.time()
out3 = run_pipeline(G, amb3, out["incidents"], closed, use_llm=True)
show("3. Shortage: 3 ambulances", out3, time.time() - t)
top3 = [i["id"] for i in out["incidents"][:3]]
print("Served:", sorted(a["incident_id"] for a in out3["assignments"]), "| top 3 by priority:", sorted(top3))