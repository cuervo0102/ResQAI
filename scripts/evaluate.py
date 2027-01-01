"""Evaluation: the agent pipeline against the baseline solver on many scenarios.

  python -m scripts.evaluate                  offline (no API calls): checks the script, pipeline equals baseline
  python -m scripts.evaluate --llm            real LLM agents (Assessment is rule-based here to save API calls)
  python -m scripts.evaluate --llm --seeds 2 --sleep 4     more scenarios, pause between runs (rate limits)

Per scenario it also closes a road on the first route and replans, to measure stability and validity.
Results: results/evaluation.csv (one row per scenario) and results/summary.csv (averages).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from simulation.earthquake import generate_event
from simulation.baseline import baseline_dispatch, plan_metrics
from simulation.events import close_road_on_route, diff_plans
from simulation.validation import validate_plan, coverage_info
from agents.assessment_agent import rule_based_assessment, _merge
from graph.workflow import run_pipeline, find_unreachable


def ratio(a, b):
    return round(a / b, 3) if b else 1.0


def run_evaluation(G, base_amb, epicenter, use_llm=False, seeds=1, magnitudes=(5.8, 6.5, 7.2), sleep=0.0):
    rows = []
    for magnitude in magnitudes:
        for seed in range(1, seeds + 1):
            for shortage in (False, True):
                ev = generate_event(G, epicenter, magnitude, seed=seed)
                if len(ev["incidents"]) < 2:
                    continue
                amb = base_amb.copy()
                if shortage:                                   # only 3 ambulances stay available
                    keep = amb[amb["status"] == "available"].head(3).index
                    amb.loc[~amb.index.isin(keep), "status"] = "unavailable"
                closed = ev["closed_roads"]
                inc = _merge(ev["incidents"], rule_based_assessment(ev["incidents"]))

                base_plan = baseline_dispatch(G, amb, inc, closed)
                base_m = plan_metrics(base_plan, inc)

                t0 = time.time()
                out = run_pipeline(G, amb, inc, closed, use_llm=use_llm)
                secs = round(time.time() - t0, 1)
                unreachable = find_unreachable(G, amb, out["incidents"], closed)
                final_errors = validate_plan(out["assignments"], amb, out["incidents"], closed,
                                             unreachable_ids=unreachable,
                                             coverage=coverage_info(G, amb, out["incidents"], closed))
                m = out["metrics"]

                # replanning test: a road closes on the first route, the pipeline replans with the old plan
                replan_ok, changes, replan_ratio = "", "", ""
                replan_fallback, failures = "", out["dispatch_failures"]
                if out["assignments"]:
                    road = close_road_on_route(G, out["assignments"][0]["route"], group="event-1",
                                               closed_roads=closed)
                    if road:
                        closed2 = closed + [road]
                        new = run_pipeline(G, amb, out["incidents"], closed2, use_llm=use_llm,
                                           previous=out["assignments"])
                        unr2 = find_unreachable(G, amb, new["incidents"], closed2)
                        errs2 = validate_plan(new["assignments"], amb, new["incidents"], closed2,
                                              unreachable_ids=unr2,
                                              coverage=coverage_info(G, amb, new["incidents"], closed2))
                        replan_ok = bool(new["approved"] and not errs2)
                        replan_fallback = bool(new["used_fallback"])
                        failures += new["dispatch_failures"]
                        changes = len(diff_plans(out["assignments"], new["assignments"]))
                        base2 = plan_metrics(baseline_dispatch(G, amb, out["incidents"], closed2,
                                                               previous=out["assignments"]), out["incidents"])
                        replan_ratio = ratio(new["metrics"]["weighted_cost"], base2["weighted_cost"])

                rows.append({
                    "magnitude": magnitude, "seed": seed, "shortage": shortage,
                    "incidents": len(inc), "ambulances": int((amb["status"] == "available").sum()),
                    "mode": "llm" if use_llm else "offline",
                    "approved": bool(out["approved"]), "attempts": out["iteration"],
                    "used_fallback": bool(out["used_fallback"]), "replan_used_fallback": replan_fallback,
                    "dispatch_failures": failures,
                    "validation_errors": len(final_errors),
                    "covered": len(out["assignments"]), "baseline_covered": base_m["assigned"],
                    "escalated": len(out["escalations"]),
                    "minutes": m["total_minutes"], "baseline_minutes": base_m["total_minutes"],
                    "cost_ratio": ratio(m["weighted_cost"], base_m["weighted_cost"]),
                    "replan_ok": replan_ok, "replan_changes": changes, "replan_cost_ratio": replan_ratio,
                    "seconds": secs,
                })
                r = rows[-1]
                print(f"M{magnitude} seed{seed} shortage={shortage!s:5}: approved={r['approved']} "
                      f"attempts={r['attempts']} covered={r['covered']}/{r['incidents']} "
                      f"fallback={r['used_fallback']} crashes={r['dispatch_failures']} "
                      f"cost_ratio={r['cost_ratio']} replan_ok={r['replan_ok']} changes={r['replan_changes']} "
                      f"({r['seconds']} s)")
                if sleep:
                    time.sleep(sleep)
    return rows


def summarise(rows):
    df = pd.DataFrame(rows)
    df["replan_cost_ratio"] = pd.to_numeric(df["replan_cost_ratio"], errors="coerce")
    df["replan_changes"] = pd.to_numeric(df["replan_changes"], errors="coerce")
    g = df.groupby("shortage")
    summary = pd.DataFrame({
        "scenarios": g.size(),
        "approved_%": (g["approved"].mean() * 100).round(0),
        "fallback_%": (g["used_fallback"].mean() * 100).round(0),
        "replan_fallback_%": (g["replan_used_fallback"].apply(lambda s: (s == True).mean()) * 100).round(0),  # noqa: E712
        "dispatch_failures": g["dispatch_failures"].sum(),
        "avg_attempts": g["attempts"].mean().round(2),
        "invalid_plans": g["validation_errors"].apply(lambda s: int((s > 0).sum())),
        "avg_cost_ratio": g["cost_ratio"].mean().round(3),
        "worst_cost_ratio": g["cost_ratio"].max().round(3),
        "replan_valid_%": (g["replan_ok"].apply(lambda s: (s == True).mean()) * 100).round(0),  # noqa: E712
        "avg_replan_changes": g["replan_changes"].mean().round(2),
        "avg_seconds": g["seconds"].mean().round(1),
    })
    return df, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="use the real LLM agents (needs an API key)")
    ap.add_argument("--seeds", type=int, default=1, help="random seeds per magnitude")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between scenarios")
    args = ap.parse_args()

    from simulation.world import load_world
    G, hospitals, base_amb = load_world()
    epicenter = (hospitals["lat"].mean(), hospitals["lon"].mean())

    rows = run_evaluation(G, base_amb, epicenter, use_llm=args.llm, seeds=args.seeds, sleep=args.sleep)
    if not rows:
        sys.exit("No scenario produced enough incidents. Is the epicenter inside the road network?")
    df, summary = summarise(rows)

    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "evaluation.csv", index=False)
    summary.to_csv(ROOT / "results" / "summary.csv")
    print("\n===== SUMMARY (shortage=False: enough ambulances, True: only 3 ambulances) =====")
    print(summary.T.to_string())
    print(f"\nSaved {len(df)} rows to results/evaluation.csv and the summary to results/summary.csv")


if __name__ == "__main__":
    main()