"""Scenario 2 screen: two earthquakes at the same time. Its state lives under its own session key."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from multiquake.session import FIRST_ORIGIN_S, MultiQuakeSession
from multiquake.signals import MAX_EPICENTER_KM, in_area
from ui import components as ui
from ui.map_lines import full_route
from ui.map_view import MapLayer, incident_at, legend
from ui.state import ai_setup, attempt, pick
from ui.theme import GREY, INK, QUAKE, UNKNOWN

ORDINAL = {"A": "First", "B": "Second"}
STEPS = ["Earthquakes", "Dispatch", "Replan"]
WIDGETS = {"multi_step": STEPS[0], "multi_which": "A", "multi_mag_a": 6.5, "multi_mag_b": 6.0, "multi_delay": 5,
           "multi_llm": True, "multi_explain_lang": "en", "multi_view": None, "multi_inc_A": None, "multi_inc_B": None}


def _new():
    # changes: {earthquake: {what, before}}, the last replan of each one; used_ai: earthquakes planned with the AI on
    return {"epicenters": {}, "session": None, "note": "", "error": "", "changes": {}, "used_ai": set(), "goto": None}


def _state():
    return st.session_state.setdefault("multi", _new())


def started():
    return bool(_state()["epicenters"])


def reset():
    st.session_state["multi"] = {**_new(), "goto": STEPS[0]}
    st.session_state["multi_which"] = "A"


def status():
    M = _state()
    sess = M["session"]
    if not sess:
        return "", f"{len(M['epicenters'])} of 2 epicenters placed"
    if len(sess.events) < len(sess.sources):
        return "bad", f"Only {len(sess.events)} of {len(sess.sources)} earthquakes separated"
    plans = [ev.result for ev in sess.events.values() if ev.result]
    if len(plans) < len(sess.events):
        return "warn", f"{len(plans)} of {len(sess.events)} earthquakes have a plan"
    if not all(p["approved"] for p in plans):
        return "bad", "A plan is not approved"
    left = sum(len(x) for p in plans for x in ui.uncovered(p))
    return ("warn", f"Plans approved, {left} not covered") if left else ("ok", "Both plans approved")


def render(G, hospitals, base_ambulances, get_idx=None):
    M = _state()
    if M["goto"]:
        st.session_state["multi_step"], M["goto"] = M["goto"], None
    if M.pop("go_to_b", False):                      # A is placed: the next click is for B
        st.session_state["multi_which"] = "B"
    sess = M["session"]
    events = sess.events if sess else {}
    if events:
        pick("multi_view", list(events), M.pop("want_event", None))
    shown = events.get(st.session_state["multi_view"]) if events else None
    selected, plan = None, {}
    if shown and shown.result:
        plan = {p["incident_id"]: p for p in shown.result["assignments"]}
        pick(f"multi_inc_{shown.id}", _options(shown, plan), M.pop("want_incident", None))
        selected = st.session_state[f"multi_inc_{shown.id}"]

    ui.kpi_strip([i for ev in events.values() for i in ev.incidents] if sess else None,
                 sess.all_closed() if sess else [], sess.fleet if sess else base_ambulances,
                 [ev.result for ev in events.values() if ev.result])
    with st.container(key="workspace"):
        left, right = st.columns([2.1, 1])
    with right, st.container(key="panel_controls"):
        st.segmented_control("Step", STEPS, key="multi_step", required=True, label_visibility="collapsed",
                             width="stretch")
        if M["error"]:
            ui.note("bad", "That step failed", M["error"])
        step = st.session_state["multi_step"]
        if step == "Earthquakes":
            _earthquakes(M, G, base_ambulances)
        elif not events:
            ui.hint("No earthquake was separated from the signals. Reset the scenario and try again." if sess else
                    "Trigger both earthquakes first.")
        else:
            st.segmented_control("Earthquake", list(events), key="multi_view", required=True,
                                 format_func=lambda e: f"Earthquake {e}")
            (_dispatch if step == "Dispatch" else _replan)(M, shown, plan)
    with left:
        _map(M, hospitals, base_ambulances, selected)
        if shown and shown.incidents:
            with st.container(key="panel_incidents"):
                ui.title(f"Incidents and assignments, earthquake {shown.id}",
                         "Click an incident on the map to select it" if shown.result else "")
                ui.incident_table(shown.incidents, shown.result, selected, QUAKE[shown.id])
        if shown and shown.result and shown.result["reasons"]:
            with st.container(key="panel_reasons"):
                ui.reasons(shown.result, "multi_explain_lang", selected)
        if shown and shown.id in M["changes"]:
            with st.container(key="panel_changes"):
                c = M["changes"][shown.id]
                ui.changes(c["what"], c["before"], shown.result, shown.diff)
        if sess:
            with st.container(key="panel_signals"):
                ui.title("Seismic signals", "Simulated recordings")
                ui.hint("Each station records both earthquakes mixed together. Each detected wave (P or S) is assigned "
                        "to one earthquake only.")
                _signals_chart(sess)
        if shown:
            ui.activity_log(shown.log, f"Agent activity log, earthquake {shown.id}")


# ------------------------------------------------------------------------------------------- the three steps
def _earthquakes(M, G, base_ambulances):
    sess = M["session"]
    if sess:
        n = len(sess.events)
        if n == len(sess.sources):
            ui.note("ok", f"{n} separate earthquakes detected", "They were found in the overlapping signals.")
        else:
            ui.note("bad", f"Only {n} of {len(sess.sources)} earthquakes could be separated", "Their waves overlap too "
                    "closely. Reset the scenario, then use a longer delay or closer magnitudes.")
        for ev in sess.events.values():
            d = ev.detection
            ui.title(f"Earthquake {ev.id}", f"{d['n_picks']} waves from {d['n_stations']} stations")
            ui.facts([("Magnitude", d["magnitude"], "estimated"), ("Started at", f"{d['time']:.1f} s", ""),
                      ("Located at", f"{d['lat']:.4f}, {d['lon']:.4f}", "")])
        ui.hint("To place new earthquakes, use Reset scenario.")
        return

    ui.title("Place two earthquakes")
    st.segmented_control("A click on the map places", ["A", "B"], key="multi_which", required=True,
                         format_func=lambda e: f"{ORDINAL[e]} earthquake ({e})")
    c1, c2 = st.columns(2)
    mags = {"A": c1.slider("Magnitude A", 5.0, 7.5, step=0.1, format="%.1f", key="multi_mag_a"),
            "B": c2.slider("Magnitude B", 5.0, 7.5, step=0.1, format="%.1f", key="multi_mag_b")}
    delay = st.slider("Second earthquake starts after (seconds)", 2, 20, key="multi_delay",
                      help="Waves need 3 to 15 seconds to reach the stations, so the signals overlap. Below "
                           "about 4 seconds a much weaker earthquake can be hidden by the stronger one.")
    pos = M["epicenters"]
    ui.facts([(f"Epicenter {e}", f"{pos[e][0]:.4f}, {pos[e][1]:.4f}" if e in pos else "Not placed", "") for e in "AB"])
    if M["note"]:
        ui.note("warn", "", M["note"])
    if st.button("Trigger both earthquakes", key="multi_trigger", type="primary", width="stretch",
                 disabled=len(pos) < 2):
        sources = [{"lat": pos[e][0], "lon": pos[e][1], "magnitude": mags[e],
                    "time": FIRST_ORIGIN_S + (delay if e == "B" else 0)} for e in "AB"]
        with st.spinner("Recording and separating the seismic signals..."):
            M["session"], M["error"] = attempt(lambda: MultiQuakeSession(G, base_ambulances, sources))
        if M["session"] and len(M["session"].events) == len(sources):
            M["goto"] = "Dispatch"
        st.rerun()


def _run(M, work, hit_ids, what=None):
    """Runs a dispatch or a change and notes which earthquakes it planned. hit_ids(result) lists them."""
    sess = M["session"]
    use_llm = st.session_state["multi_llm"]
    before = {e: ui.plan_numbers(ev.result) for e, ev in sess.events.items() if ev.result}
    with st.spinner("Replanning..." if what else "Agents are working..." if use_llm else "The solver is working...",
                    show_time=True):
        got, M["error"] = attempt(lambda: work(use_llm))
    M["note"] = ""
    if M["error"]:
        return got
    hit = hit_ids(got) or []
    M["used_ai"] = (M["used_ai"] | set(hit)) if use_llm else M["used_ai"] - set(hit)
    M["changes"] = {e: {"what": what, "before": before[e]} for e in hit} if what else {}
    return got


def _dispatch(M, ev, plan):
    sess = M["session"]
    on = st.toggle("Use LLM agents", key="multi_llm",
                   help="Off = offline solver, no API calls. On = the AI proposes a plan, code checks it.")
    ui.ai_hint(on, ai_setup()[0])
    waiting = [e for e, x in sess.events.items() if not x.result]
    if waiting:
        if st.button("Run dispatch for every earthquake", key="multi_run_all", type="primary", width="stretch"):
            _run(M, sess.dispatch_all, lambda _: waiting)
            st.rerun()
    if not ev.result:
        if st.button(f"Run dispatch for {ev.id} only", key=f"multi_run_{ev.id}", width="stretch"):
            _run(M, lambda ai: sess.dispatch(ev.id, ai), lambda _: [ev.id])
            st.rerun()
        ui.hint(f"Earthquake {ev.id} has {len(ev.incidents)} incidents waiting. An ambulance sent to one earthquake is "
                "not offered to the other.")
        return
    ui.dispatch_result(ev.result, ev.id in M["used_ai"])


def _options(ev, plan):
    return sorted(plan) + sorted(i["id"] for i in ev.incidents if i["id"] not in plan)


def _replan(M, ev, plan):
    sess = M["session"]
    if not ev.result:
        ui.hint(f"Run the dispatch for earthquake {ev.id} first. This step changes a plan that already exists.")
        return
    options = _options(ev, plan)
    if not options:
        ui.hint("This earthquake caused no incidents.")
        return
    iid = st.selectbox("Incident", options, key=f"multi_inc_{ev.id}")
    p = plan.get(iid)
    ui.incident_card(next(i for i in ev.incidents if i["id"] == iid), p, ev.result)
    on = st.toggle("Use LLM agents", key="multi_llm", help="Off = offline solver, no API calls.")
    ui.ai_hint(on, ai_setup()[0])
    if not p:
        ui.hint("No ambulance is on its way to this incident, so there is no route or ambulance to change. "
                "Choose a covered incident.")
    pressed, hit = False, None
    if st.button("Close a road on its route", key=f"multi_close_{ev.id}", width="stretch", disabled=not p):
        hit = _run(M, lambda ai: sess.close_road(ev.id, iid, ai), lambda h: h, f"Road closed on the route of {iid}")
        pressed = True
    unit = p["ambulance_id"] if p else "the ambulance"
    if st.button(f"Take {unit} out of service", key=f"multi_out_{ev.id}", width="stretch", disabled=not p):
        hit = _run(M, lambda ai: sess.take_out(unit, ai), lambda h: h, f"{unit} out of service")
        pressed = True
    if pressed:
        if not M["error"]:
            M["note"] = ("This ambulance is already next to the incident, so there is no road to close."
                         if hit is None else f"Replanned: earthquake {' and '.join(hit)}. See What changed under the map.")
        st.rerun()
    if M["note"]:
        ui.note(ui.plan_status(ev.result)[0] if M["changes"] else "info", "", M["note"])
    if ev.result.get("used_fallback"):
        ui.note("warn", "The AI did not make this plan", ev.result["fallback_reason"])


# ------------------------------------------------------------------------------------------- signals and map
def _signals_chart(sess):
    """One row per station: the mixed signal in grey, each wave coloured by the earthquake it belongs to."""
    t, step = sess.recording["time"], 4
    names = [f"ST{k + 1}" for k in range(len(sess.recording["traces"]))]
    rows = []
    for name, trace in zip(names, sess.recording["traces"]):
        n = len(trace) // step * step
        block = trace[:n].reshape(-1, step)
        peak = np.abs(trace).max()
        rows.append(pd.DataFrame({"station": name, "time": t[:n:step],
                                  "low": block.min(axis=1) / peak, "high": block.max(axis=1) / peak}))
    label = {n: f"Earthquake {e}" for n, e in enumerate(sess.events)}
    picks = pd.DataFrame([{"station": p["station"], "time": round(p["time"], 2), "wave": p["phase"] or "?",
                           "belongs to": label.get(p["event"], "Unassigned")} for p in sess.picks])
    domain = list(label.values()) + ["Unassigned"]
    colors = [QUAKE[e] for e in sess.events] + [UNKNOWN]
    x = alt.X("time:Q", title="Seconds since the recording started", axis=alt.Axis(grid=False),
              scale=alt.Scale(domain=[0, float(t[-1])], nice=False))
    # one table for both layers, otherwise the facet repeats every wave marker on every station
    data = pd.concat([pd.concat(rows).assign(kind="signal"), picks.assign(kind="wave")])
    only_waves = alt.datum.kind == "wave"
    wave = alt.Chart().transform_filter(alt.datum.kind == "signal").mark_area(
        color="#7b858e", line={"color": "#7b858e", "strokeWidth": 1}).encode(
        x=x, y=alt.Y("low:Q", title=None, axis=None, scale=alt.Scale(domain=[-1, 1])), y2="high:Q")
    marks = alt.Chart().transform_filter(only_waves).mark_rule(strokeWidth=2).encode(
        x="time:Q", color=alt.Color("belongs to:N", scale=alt.Scale(domain=domain, range=colors),
                                    legend=alt.Legend(orient="top", title=None)),
        tooltip=["station:N", "time:Q", "wave:N", "belongs to:N"])
    text = alt.Chart().transform_filter(only_waves).mark_text(dx=7, dy=-14, fontSize=10, color=INK).encode(
        x="time:Q", y=alt.value(20), text="wave:N")
    chart = alt.layer(wave, marks, text, data=data).properties(width=760, height=34).facet(
        row=alt.Row("station:N", title=None, sort=names,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelColor=GREY))).configure_facet(
        spacing=4).configure_view(stroke=None).properties(
        background="transparent")
    st.altair_chart(chart, alt="Seismic signal of each station with the detected waves")
    with st.expander("Waves as a table"):
        st.dataframe(picks.sort_values(["time"]), hide_index=True)


def _map(M, hospitals, base_ambulances, selected):
    sess = M["session"]
    events = list(sess.events.values()) if sess else []
    layer = MapLayer(hospitals)
    for ev in events:
        layer.area(ev.impact["epicenter"], ev.impact["radius_km"], QUAKE[ev.id])
        layer.closed(ev.closed, label=f" (earthquake {ev.id})")
    lines = []
    for ev in events:
        inc = {i["id"]: i for i in ev.incidents}
        for p in (ev.result["assignments"] if ev.result else []):
            h, i = hospitals[hospitals["name"] == p["from"]].iloc[0], inc[p["incident_id"]]
            lines.append({"incident": p["incident_id"], "color": QUAKE[ev.id],
                          "points": full_route(p["route"]["coords"], (h.lat, h.lon), (i["lat"], i["lon"])),
                          "tooltip": f"{p['ambulance_id']} to {p['incident_id']}, {p['minutes']} min"})
    layer.routes(lines, selected)

    amb = sess.fleet if sess else base_ambulances
    sent = sess.committed(None) if sess else set()
    free = amb[(amb["status"] == "available") & ~amb["ambulance_id"].isin(sent)]
    layer.hospital_markers(free["home_hospital_id"].value_counts().to_dict())
    for e, pos in ({ev.id: ev.impact["epicenter"] for ev in events} if sess else M["epicenters"]).items():
        layer.epicenter(pos, f"Epicenter {e}", QUAKE[e], e)
    for ev in events:
        layer.incidents(ev.incidents, ev.result, selected, edge=QUAKE[ev.id])

    with st.container(key="panel_map", gap="small"):
        place, thing = layer.show("multi_map")
        legend({f"Earthquake {e}, area and routes": c for e, c in QUAKE.items()})
    if (place or thing) and not sess:
        place = place or thing
        which = st.session_state["multi_which"]
        if in_area(*place):
            M["epicenters"][which], M["note"] = place, ""
            M["go_to_b"] = which == "A" and "B" not in M["epicenters"]
        else:
            M["note"] = f"Place the epicenter within {MAX_EPICENTER_KM:.0f} km of the city centre."
        st.rerun()
    for ev in events if thing else []:
        hit = incident_at(ev.incidents, thing)
        if hit and hit != selected:
            M["want_event"] = ev.id
            if ev.result:
                M["want_incident"] = hit
            st.rerun()
