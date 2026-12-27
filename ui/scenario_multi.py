"""Scenario 2 screen: two earthquakes at the same time. Its state lives under its own session key."""
import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from multiquake.session import FIRST_ORIGIN_S, MultiQuakeSession
from multiquake.signals import MAX_EPICENTER_KM, in_area
from ui.map_lines import add_closed_roads, add_routes, full_route

COLORS = {"A": "#2a78d6", "B": "#b0308f"}        # validated as distinguishable for colour-blind readers
UNKNOWN = "#8a8a8a"
ORDINAL = {"A": "First", "B": "Second"}


def _state():
    return st.session_state.setdefault("multi", {"epicenters": {}, "session": None, "click": None, "note": ""})


def _setup(M):
    """Placing the two epicentres and starting the scenario."""
    if M.pop("go_to_b", False):                      # A is placed: the next click is for B
        st.session_state["multi_which"] = "B"
    which = st.radio("A click on the map places", ["A", "B"], horizontal=True, key="multi_which",
                     format_func=lambda e: f"{ORDINAL[e]} earthquake ({e})")
    c1, c2 = st.columns(2)
    mags = {"A": c1.slider("Magnitude A", 5.0, 7.5, 6.5, 0.1, key="multi_mag_a"),
            "B": c2.slider("Magnitude B", 5.0, 7.5, 6.0, 0.1, key="multi_mag_b")}
    delay = st.slider("Second earthquake starts after (seconds)", 2, 20, 5, key="multi_delay",
                      help="Waves need 3 to 15 seconds to reach the stations, so the signals overlap. Below "
                           "about 4 seconds a much weaker earthquake can be hidden by the stronger one.")
    for e in "AB":
        pos = M["epicenters"].get(e)
        st.write(f"**{e}** epicenter: " + (f"{pos[0]:.4f}, {pos[1]:.4f}" if pos else "not placed yet"))
    if M["note"]:
        st.warning(M["note"])
    if st.button("1. Trigger both earthquakes", disabled=len(M["epicenters"]) < 2):
        sources = [{"lat": M["epicenters"][e][0], "lon": M["epicenters"][e][1], "magnitude": mags[e],
                    "time": FIRST_ORIGIN_S + (delay if e == "B" else 0)} for e in "AB"]
        with st.spinner("Recording and separating the seismic signals..."):
            M["session"] = MultiQuakeSession(M["G"], M["ambulances"], sources)
        st.rerun()
    return which


def _event_panel(sess, ev, use_llm):
    d, out = ev.detection, ev.result
    st.markdown(f"**Earthquake {ev.id}** · status: **{ev.status}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Magnitude", d["magnitude"])
    c2.metric("Incidents", len(ev.incidents))
    c3.metric("Closed road stretches", len({c["group"] for c in ev.closed}))
    st.caption(f"Located at {d['lat']:.4f}, {d['lon']:.4f} · started at {d['time']:.1f} s · "
               f"{d['n_picks']} waves from {d['n_stations']} stations")

    if not out:
        if st.button(f"2. Run dispatch for {ev.id} only", key=f"multi_run_{ev.id}"):
            with st.spinner(f"Agents are working on earthquake {ev.id}..."):
                sess.dispatch(ev.id, use_llm)
            st.rerun()
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Plan", "Approved" if out["approved"] else "NOT approved")
    c2.metric("Covered", f"{len(out['assignments'])}/{len(ev.incidents)}")
    c3.metric("Total minutes", out["metrics"]["total_minutes"])
    st.info(out["critic_feedback"].get("summary", ""))
    if out["escalations"]:
        st.warning(f"Escalate to human coordinators (unreachable): {out['escalations']}")
    if out.get("used_fallback"):
        st.warning("The LLM plan failed validation, so the baseline solver plan is shown.")
    by_inc = {i["id"]: i for i in ev.incidents}
    st.dataframe(pd.DataFrame([{
        "incident": p["incident_id"], "priority": by_inc[p["incident_id"]].get("priority"),
        "severity": by_inc[p["incident_id"]].get("severity"), "ambulance": p["ambulance_id"],
        "from": p["from"], "minutes": p["minutes"]} for p in out["assignments"]]), hide_index=True)

    assigned = {p["incident_id"]: p for p in out["assignments"]}
    if assigned:
        st.markdown("**3. Change the situation and replan**")
        iid = st.selectbox("Incident", sorted(assigned), key=f"multi_inc_{ev.id}")
        unit = assigned[iid]["ambulance_id"]
        c1, c2 = st.columns(2)
        hit, pressed = None, False
        if c1.button("Close a road on its route", key=f"multi_close_{ev.id}"):
            with st.spinner("Replanning..."):
                hit, pressed = sess.close_road(ev.id, iid, use_llm), True
        if c2.button(f"Take {unit} out of service", key=f"multi_out_{ev.id}"):
            with st.spinner("Replanning..."):
                hit, pressed = sess.take_out(unit, use_llm), True
        if pressed:
            _state()["note"] = ("This ambulance is already next to the incident, so there is no road to close."
                                if hit is None else f"Replanned: earthquake {' and '.join(hit)}.")
            st.rerun()
    if ev.diff:
        st.markdown("**What changed**")
        st.dataframe(pd.DataFrame(ev.diff), hide_index=True)
    with st.expander(f"Agent activity log ({ev.id})"):
        st.code("\n".join(ev.log))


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
    colors = [COLORS[e] for e in sess.events] + [UNKNOWN]
    x = alt.X("time:Q", title="Seconds since the recording started", axis=alt.Axis(grid=False),
              scale=alt.Scale(domain=[0, float(t[-1])], nice=False))
    # one table for both layers, otherwise the facet repeats every wave marker on every station
    data = pd.concat([pd.concat(rows).assign(kind="signal"), picks.assign(kind="wave")])
    only_waves = alt.datum.kind == "wave"
    wave = alt.Chart().transform_filter(alt.datum.kind == "signal").mark_area(color="#9a9a9a", line={"color": "#9a9a9a", "strokeWidth": 1}).encode(
        x=x, y=alt.Y("low:Q", title=None, axis=None, scale=alt.Scale(domain=[-1, 1])), y2="high:Q")
    marks = alt.Chart().transform_filter(only_waves).mark_rule(strokeWidth=2).encode(
        x="time:Q", color=alt.Color("belongs to:N", scale=alt.Scale(domain=domain, range=colors),
                                    legend=alt.Legend(orient="top", title=None)),
        tooltip=["station:N", "time:Q", "wave:N", "belongs to:N"])
    text = alt.Chart().transform_filter(only_waves).mark_text(dx=7, dy=-14, fontSize=10).encode(
        x="time:Q", y=alt.value(20), text="wave:N")
    chart = alt.layer(wave, marks, text, data=data).properties(width=780, height=40).facet(
        row=alt.Row("station:N", title=None, sort=names,
                    header=alt.Header(labelAngle=0, labelAlign="left"))).configure_facet(
        spacing=4).configure_view(stroke=None)
    st.altair_chart(chart)
    with st.expander("Waves as a table"):
        st.dataframe(picks.sort_values(["time"]), hide_index=True)


def _map(M, hospitals, base_ambulances):
    sess = M["session"]
    m = folium.Map(location=[hospitals["lat"].mean(), hospitals["lon"].mean()], zoom_start=13)
    if sess:
        for ev in sess.events.values():
            folium.Circle(ev.impact["epicenter"], radius=ev.impact["radius_km"] * 1000, color=COLORS[ev.id],
                          fill=True, fill_opacity=0.06, interactive=False).add_to(m)
            add_closed_roads(m, ev.closed, label=f" (earthquake {ev.id})")
        lines = []
        for ev in sess.events.values():
            inc = {i["id"]: i for i in ev.incidents}
            for p in (ev.result["assignments"] if ev.result else []):
                h, i = hospitals[hospitals["name"] == p["from"]].iloc[0], inc[p["incident_id"]]
                lines.append({"points": full_route(p["route"]["coords"], (h.lat, h.lon), (i["lat"], i["lon"])),
                              "color": COLORS[ev.id],
                              "tooltip": f"{p['incident_id']} <- {p['ambulance_id']} ({p['minutes']} min)"})
        add_routes(m, lines)

    amb = base_ambulances
    if sess:
        amb = sess.fleet.copy()
        amb.loc[amb["ambulance_id"].isin(sess.committed(None)), "status"] = "sent"
    for r in hospitals.itertuples():
        free = int(((amb["home_hospital_id"] == r.hospital_id) & (amb["status"] == "available")).sum())
        folium.Marker([r.lat, r.lon], tooltip=f"{r.name} | free ambulances: {free}",
                      icon=folium.Icon(color="blue", icon="plus-sign")).add_to(m)

    places = ({ev.id: ev.impact["epicenter"] for ev in sess.events.values()} if sess else M["epicenters"])
    for e, pos in places.items():
        folium.Marker(list(pos), tooltip=f"Epicenter {e}", icon=folium.DivIcon(
            icon_size=(30, 30), icon_anchor=(15, 15),
            html=f"<div style='width:30px;height:30px;border-radius:50%;background:{COLORS[e]};color:#fff;"
                 f"border:3px solid #fff;box-shadow:0 0 4px #000;box-sizing:border-box;text-align:center;"
                 f"font:bold 15px/24px sans-serif'>{e}</div>")).add_to(m)
    if sess:
        for ev in sess.events.values():
            covered = {p["incident_id"] for p in (ev.result["assignments"] if ev.result else [])}
            for i in ev.incidents:
                fill = ("#d62728" if i["raw_damage"] >= 0.5 else "#ff7f0e" if i["raw_damage"] >= 0.3 else "#2ca02c")
                tag = "" if not ev.result else (" | COVERED" if i["id"] in covered else " | NOT COVERED")
                folium.CircleMarker([i["lat"], i["lon"]], radius=8, color=COLORS[ev.id], weight=3, fill=True,
                                    fill_color=fill, fill_opacity=1,
                                    tooltip=f"{i['id']}: {i['report']} ({i['people_affected']} people){tag}"
                                    ).add_to(m)
    return st_folium(m, height=700, width=None, returned_objects=["last_clicked"], key="multi_map")


def render(G, hospitals, base_ambulances):
    M = _state()
    M["G"], M["ambulances"] = G, base_ambulances
    sess = M["session"]
    left, right = st.columns([3, 2])
    which = None
    with right:
        if sess is None:
            which = _setup(M)
        else:
            if st.button("Start over with new earthquakes"):
                M.update(epicenters={}, session=None, note="")
                st.rerun()
            n = len(sess.events)
            if n == len(sess.sources):
                st.success(f"{n} separate earthquakes detected in the overlapping signals.")
            else:
                st.error(f"Only {n} of {len(sess.sources)} earthquakes could be separated: their waves overlap "
                         "too closely. Start over with a longer delay or closer magnitudes.")
            if n:
                use_llm = st.checkbox("Use LLM agents (untick = offline solver, no API calls)", value=True,
                                      key="multi_llm")
                if any(not ev.result for ev in sess.events.values()):
                    if st.button("2. Run dispatch for every earthquake"):
                        with st.spinner("Agents are working on each earthquake separately..."):
                            sess.dispatch_all(use_llm)
                        st.rerun()
                if M["note"]:
                    st.info(M["note"])
                # a keyed choice, not st.tabs: tabs jump back to the first one after a replan
                shown = st.radio("Show", list(sess.events), horizontal=True, key="multi_view",
                                 format_func=lambda e: f"Earthquake {e}")
                _event_panel(sess, sess.events[shown], use_llm)
    with left:
        out = _map(M, hospitals, base_ambulances)
        if sess:
            st.caption("Line and ring colour = earthquake. Dot fill = damage (red high, orange medium, green low). "
                       "Red with a white centre = closed road. Shared streets show both colours as stripes.")
            st.subheader("Seismic signals")
            st.caption("Simulated recordings. Each station records both earthquakes mixed together; each detected "
                       "wave (P or S) is assigned to one earthquake only.")
            _signals_chart(sess)

    if sess is None and out and out.get("last_clicked"):
        click = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
        if click != M["click"]:
            M["click"] = click
            if in_area(*click):
                M["epicenters"][which], M["note"] = click, ""
                M["go_to_b"] = which == "A" and "B" not in M["epicenters"]
            else:
                M["note"] = f"Place the epicenter within {MAX_EPICENTER_KM:.0f} km of the city centre."
            st.rerun()
