"""The screens drive the real simulation offline, and never show more than it returned. No browser, no API key."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from graph.workflow import run_pipeline
from simulation.earthquake import generate_event
from simulation.world import load_world
from ui import components

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")
EPICENTER = (31.6338, -8.0061)


@pytest.fixture(scope="module")
def world():
    return load_world()


def start(**state):
    at = AppTest.from_file(APP, default_timeout=60)
    for k in ("llm_dispatch", "llm_replan", "llm_intake", "multi_llm"):
        at.session_state[k] = False
    for k, v in state.items():
        at.session_state[k] = v
    return ok(at.run())


def ok(at):
    assert not at.exception, at.exception
    return at


def press(at, key):
    return ok(next(b for b in at.button if b.key == key).click().run())


def go(at, step, key="step"):
    at.session_state[key] = step
    return ok(at.run())


def dispatched():
    return press(press(start(epicenter=EPICENTER), "trigger"), "run")


def test_actions_wait_for_what_they_need():
    at = start()
    assert next(b for b in at.button if b.key == "trigger").disabled
    for step in ("Dispatch", "Replan", "Reports"):
        assert {b.key for b in go(at, step).button} == {"reset"}


def test_plan_is_exactly_the_one_of_the_pipeline(world):
    G, _, ambulances = world
    ev = generate_event(G, EPICENTER, 6.5)
    want = run_pipeline(G, ambulances, ev["incidents"], ev["closed_roads"], use_llm=False)
    got = dispatched().session_state["result"]
    assert got["assignments"] == want["assignments"]
    assert got["metrics"] == want["metrics"] and got["escalations"] == want["escalations"]


def test_replanning_and_field_reports():
    at = go(dispatched(), "Replan")
    unit = at.session_state["result"]["assignments"][0]["ambulance_id"]
    n_closed = len(at.session_state["closed"])
    at = press(at, "take_out")
    assert unit not in {p["ambulance_id"] for p in at.session_state["result"]["assignments"]}
    at = press(at, "close_road")
    assert len(at.session_state["closed"]) == n_closed + 1
    at = go(at, "Reports")
    at.text_area[0].set_value("شارع علال الفاسي مغلق بسبب الأنقاض. انهارت بناية قرب مصحة توبقال، 6 أشخاص محاصرين.")
    at = ok(next(b for b in at.button if b.label == "Process field reports").click().run())
    assert len(at.session_state["intake"]["applied"]) == 2
    assert any(i["id"] == "INC-010" for i in at.session_state["incidents"])


def test_state_survives_a_change_of_scenario_and_reset_clears_it():
    at = dispatched()
    plan = at.session_state["result"]["assignments"]
    at.session_state["magnitude"] = 7.0
    at = go(at, "Scenario 2: Multiple earthquakes", "scenario")
    at = go(at, "Scenario 1: Single earthquake", "scenario")
    assert at.session_state["result"]["assignments"] == plan and at.session_state["magnitude"] == 7.0
    at = press(at, "reset")
    assert at.session_state["epicenter"] is None and at.session_state["result"] is None


def test_a_crash_keeps_the_old_plan(monkeypatch):
    at = go(dispatched(), "Replan")
    old, closed = at.session_state["result"], at.session_state["closed"]

    def crash(*a, **k):
        raise RuntimeError("solver down")
    monkeypatch.setattr("ui.scenario_single.run_pipeline", crash)
    at = press(at, "close_road")
    assert at.session_state["result"] is old and at.session_state["closed"] == closed
    assert "solver down" in at.session_state["error"]


def test_two_earthquakes():
    at = start(scenario="Scenario 2: Multiple earthquakes")
    at.session_state["multi"]["epicenters"] = {"A": (31.65, -8.02), "B": (31.61, -7.96)}
    at = press(press(ok(at.run()), "multi_trigger"), "multi_run_all")
    events = at.session_state["multi"]["session"].events
    assert len(events) == 2 and all(ev.result["approved"] for ev in events.values())
    at = press(go(at, "Replan", "multi_step"), "multi_out_A")
    assert at.session_state["multi"]["changes"]
    press(at, "reset")
    assert at.session_state["multi"]["session"] is None


def plan(approved, assigned, escalations=()):
    return {"approved": approved, "incidents": [{"id": "INC-001"}, {"id": "INC-002"}],
            "assignments": [{"incident_id": i} for i in assigned], "escalations": list(escalations)}


def test_only_an_approved_full_plan_looks_like_a_success():
    assert components.plan_status(plan(True, ["INC-001", "INC-002"]))[0] == "ok"
    assert components.plan_status(plan(True, ["INC-001"], ["INC-002"]))[0] == "warn"
    assert components.plan_status(plan(False, ["INC-001", "INC-002"]))[0] == "bad"


def test_text_from_reports_is_shown_and_never_run(monkeypatch):
    shown = []
    monkeypatch.setattr(components.st, "html", shown.append)
    components.note("warn", "", "<script>x</script>", ["<img src=x onerror=y>"])
    assert "<script" not in shown[0] and "<img" not in shown[0]


@pytest.mark.parametrize("change, seen, unseen", [
    ({"approved": False, "validation_errors": ["no_route: x"]}, ["Plan not approved", "no_route: x"], "All 9 incidents"),
    ({"used_fallback": True, "fallback_reason": "The LLM plan failed validation; solver used."},
     ["The AI did not make this plan", "Review of the rejected AI plan"], "AI agents"),
    ({"baseline_metrics": {"assigned": 9, "total_minutes": 1.0, "weighted_cost": 1.0}},
     ["AI agents", "min slower"], "The AI did not make this plan"),
])
def test_verdict_of_an_ai_plan_is_shown_as_it_is(monkeypatch, change, seen, unseen):
    monkeypatch.setattr("ui.scenario_single.run_pipeline",
                        lambda *a, **k: {**run_pipeline(*a, **{**k, "use_llm": False}), **change})
    at = start(epicenter=EPICENTER, llm_dispatch=True)
    at = press(press(at, "trigger"), "run")
    page = " ".join(str(h.proto.body) for h in at.get("html"))
    assert all(s in page for s in seen) and unseen not in page


def page(at):
    return " ".join(str(h.proto.body) for h in at.get("html"))


def test_reasons_are_shown_and_the_ai_explains_on_request(monkeypatch):
    at = dispatched()
    out = at.session_state["result"]
    assert all(r["facts"][0] in page(at).replace("&#x27;", "'") for r in out["reasons"])
    calls = []

    def fake(out, lang):
        calls.append(lang)
        return {"language": lang, "overview": "Résumé", "rejected": [],
                "items": {out["reasons"][0]["incident_id"]: "Parce que <b>c'est</b> proche."}}
    monkeypatch.setattr("ui.components.explain", fake)
    monkeypatch.setattr("ui.components.ai_setup", lambda: (True, "m"))
    at = go(at, "fr", "explain_lang")
    assert calls == []                                        # choosing a language costs nothing
    at = press(at, "explain_lang_go")
    at = go(at, "Replan")
    assert calls == ["fr"] and "Parce que &lt;b&gt;" in page(at)
    assert "Parce que" not in page(press(at, "take_out"))     # a new plan needs a new explanation


def test_ai_reading_is_compared_with_the_rules(monkeypatch):
    from agents.intake_agent import _event
    text = "واحد الدار طاحت حدا مستشفى ابن طفيل وكاينين شي خمسة د الناس لداخل"
    monkeypatch.setattr("agents.intake_agent._llm_parse", lambda t: [_event(
        type="new_incident", language="darija", quote=text, location_hint="مستشفى ابن طفيل", people_affected=5,
        description="House collapsed, five people inside.", confidence="high")])
    at = go(dispatched(), "Reports")
    at.session_state["llm_intake"] = True
    at.text_area[0].set_value(text)
    at = ok(next(b for b in at.button if b.label == "Process field reports").click().run())
    assert text in page(at) and "Darija" in page(at)
    assert "With the AI: 1 change applied. Keyword rules on the same text: 0." in page(at)
