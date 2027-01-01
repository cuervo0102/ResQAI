"""Real model check of the language work: reads the four example reports, then explains one plan in three languages.
7 model calls, spaced out for free plans. Saves the answers: python -m scripts.test_language answers.json"""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.explain_agent import explain
from agents.intake_agent import _llm_parse, apply_events, quoted, rule_based_parse
from graph.workflow import run_pipeline
from simulation.earthquake import generate_event
from simulation.resolve import edge_name_index
from simulation.world import load_world
from ui.scenario_single import EXAMPLES

PAUSE = 6
sys.stdout.reconfigure(encoding="utf-8")
G, hospitals, ambulances = load_world()
epicenter = (31.6338, -8.0061)
quake = generate_event(G, epicenter, 6.5)
idx = edge_name_index(G)
saved = {"reports": {}, "explanations": {}}


def ask(work):
    t = time.time()
    try:
        return work(), round(time.time() - t, 1)
    except Exception as e:
        print(f"  FAILED {type(e).__name__}: {str(e)[:200]}")
        return None, round(time.time() - t, 1)
    finally:
        time.sleep(PAUSE)


def result(events):
    return apply_events(events, G, hospitals, ambulances, quake["closed_roads"], quake["incidents"], epicenter, idx)


for name, text in EXAMPLES.items():
    events, secs = ask(lambda: _llm_parse(text))
    saved["reports"][name] = events
    print(f"\n{name} ({secs} s)")
    if events is None:
        continue
    for e, o in zip(events, result(events)["outcomes"]):
        print(f"  {e['type']} | {e['language']} | {e['confidence']} | {e['location_hint']} -> {o['status']}: {o['text']}"
              f" | quote {'ok' if quoted(e, text) else 'NOT IN TEXT'}")
    print("  keyword rules:", result(rule_based_parse(text, G, hospitals, ambulances, idx))["applied"])

out = run_pipeline(G, ambulances, quake["incidents"], quake["closed_roads"], use_llm=False)
for lang in ("fr", "ar", "darija"):
    got, secs = ask(lambda: explain(out, lang))
    saved["explanations"][lang] = got
    if got:
        print(f"\n{lang} ({secs} s), rejected {got['rejected']}\n  {got['overview']}")
        for iid, text in got["items"].items():
            print(f"  {iid}: {text}")
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
