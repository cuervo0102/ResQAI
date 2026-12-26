import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from simulation.world import load_world
from simulation.earthquake import generate_event
from simulation.events import close_road_on_route, set_unavailable, diff_plans
from simulation.resolve import edge_name_index
from agents.intake_agent import parse_reports, apply_events
from graph.workflow import run_pipeline

st.set_page_config(page_title="ResQAI", layout="wide")
st.title("ResQAI: Disaster Response Simulator")
st.caption("Educational simulation. All casualties, ambulances and capacities are fictional. "
           "Never use it for real emergencies. Map data © OpenStreetMap contributors.")

PALETTE = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#7f7f7f", "#393b79", "#637939", "#8c6d31", "#843c39"]


@st.cache_resource
def get_world():
    return load_world()


G, hospitals, base_ambulances = get_world()


@st.cache_resource
def get_idx():
    return edge_name_index(G)


S = st.session_state
for key, default in [("epicenter", None), ("event", None), ("incidents", None), ("closed", []),
                     ("amb", None), ("result", None), ("diff", []), ("history", []),
                     ("n_events", 0), ("intake", None)]:
    S.setdefault(key, default)

def run(incidents, closed, amb, use_llm, previous=None):
    return run_pipeline(G, amb, incidents, closed, use_llm=use_llm, previous=previous)


left, right = st.columns([3, 2])

# ------------------------------------------------------------------ controls
with right:
    magnitude = st.slider("Magnitude", 5.0, 7.5, 6.5, 0.1)
    st.write("Click on the map to place the epicenter.")
    if S.epicenter:
        st.success(f"Epicenter: {S.epicenter[0]:.4f}, {S.epicenter[1]:.4f}")

    if st.button("1. Trigger earthquake", disabled=S.epicenter is None):
        ev = generate_event(G, S.epicenter, magnitude)
        S.event, S.incidents, S.closed = ev, ev["incidents"], list(ev["closed_roads"])
        S.amb, S.result, S.diff, S.history, S.n_events = base_ambulances.copy(), None, [], [], 0
        S.intake = None
        st.rerun()

    ev = S.event
    if ev:
        c1, c2 = st.columns(2)
        c1.metric("Incidents", len(ev["incidents"]))
        c2.metric("Closed road stretches", len({c.get("group") for c in S.closed}))
        use_llm = st.checkbox("Use LLM agents (untick = offline solver, no API calls)", value=True)

        if st.button("2. Run dispatch"):
            with st.spinner("Agents are working..."):
                out = run(S.incidents, S.closed, S.amb, use_llm)
            S.result, S.incidents, S.diff, S.history = out, out["incidents"], [], list(out["log"])
            st.rerun()

    out = S.result
    if out:
        m, b = out["metrics"], out["baseline_metrics"]
        st.subheader("Result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "Approved" if out["approved"] else "NOT approved")
        c2.metric("Covered", f"{len(out['assignments'])}/{len(S.incidents)}")
        c3.metric("Attempts", out["iteration"])
        c1, c2 = st.columns(2)
        c1.metric("Total minutes", m["total_minutes"])
        c2.metric("Baseline solver minutes", b["total_minutes"])
        st.info(out["critic_feedback"].get("summary", ""))
        if out["escalations"]:
            st.warning(f"Escalate to human coordinators (unreachable): {out['escalations']}")
        if out.get("used_fallback"):
            st.warning("The LLM plan failed validation, so the baseline solver plan is shown.")

        by_inc = {i["id"]: i for i in S.incidents}
        st.dataframe(pd.DataFrame([{
            "incident": p["incident_id"], "priority": by_inc[p["incident_id"]].get("priority"),
            "severity": by_inc[p["incident_id"]].get("severity"), "ambulance": p["ambulance_id"],
            "from": p["from"], "minutes": p["minutes"]} for p in out["assignments"]]),
            hide_index=True)

        st.subheader("3. Change the situation and replan")
        use_llm_r = st.checkbox("Use LLM agents when replanning", value=True, key="llm_replan")
        assigned = {p["incident_id"]: p for p in out["assignments"]}
        if assigned:
            iid = st.selectbox("Incident", sorted(assigned))
            p = assigned[iid]
            cc1, cc2 = st.columns(2)
            if cc1.button("Close a road on its route"):
                S.n_events += 1
                road = close_road_on_route(G, p["route"], group=f"event-{S.n_events}",
                                           closed_roads=S.closed)
                if road:
                    old = out["assignments"]
                    S.closed = S.closed + [road]
                    with st.spinner("Replanning..."):
                        new = run(S.incidents, S.closed, S.amb, use_llm_r, previous=old)
                    S.diff = diff_plans(old, new["assignments"])
                    S.result, S.incidents = new, new["incidents"]
                    S.history += [f"--- EVENT {S.n_events}: road closed on the route of {iid} ---"] + new["log"]
                    st.rerun()
            if cc2.button(f"Take {p['ambulance_id']} out of service"):
                S.n_events += 1
                old = out["assignments"]
                S.amb = set_unavailable(S.amb, p["ambulance_id"])
                with st.spinner("Replanning..."):
                    new = run(S.incidents, S.closed, S.amb, use_llm_r, previous=old)
                S.diff = diff_plans(old, new["assignments"])
                S.result, S.incidents = new, new["incidents"]
                S.history += [f"--- EVENT {S.n_events}: {p['ambulance_id']} out of service ---"] + new["log"]
                st.rerun()

        # ---------------------------------------------------------- field reports
        st.subheader("4. Field reports")
        reports_text = st.text_area(
            "Paste field reports (English, French or Arabic)", height=140, key="reports_text",
            placeholder="e.g. The road Rue Ibn Toumert is blocked by rubble. AMB-004 has broken down.")
        use_llm_i = st.checkbox("Use the LLM to read the reports (untick = keyword rules)",
                                value=True, key="llm_intake")
        if st.button("Process field reports") and reports_text.strip():
            with st.spinner("Reading the reports..."):
                events, src = parse_reports(reports_text, G, hospitals, S.amb,
                                            use_llm=use_llm_i, idx=get_idx())
                res = apply_events(events, G, hospitals, S.amb, S.closed, S.incidents,
                                   epicenter=S.epicenter, idx=get_idx())
            S.intake = {"source": src, "applied": res["applied"], "unresolved": res["unresolved"]}
            if res["applied"]:
                old = out["assignments"]
                S.closed, S.amb, S.incidents = res["closed"], res["ambulances"], res["incidents"]
                with st.spinner("Replanning..."):
                    new = run(S.incidents, S.closed, S.amb, use_llm_r, previous=old)
                S.diff = diff_plans(old, new["assignments"])
                S.result, S.incidents = new, new["incidents"]
                S.n_events += 1
                S.history += [f"--- FIELD REPORTS ({src}): {len(res['applied'])} applied, "
                              f"{len(res['unresolved'])} need a human ---"] + new["log"]
            st.rerun()

        if S.intake:
            st.caption(f"Reports read by: {S.intake['source']}")
            for a in S.intake["applied"]:
                st.success(a)
            for u in S.intake["unresolved"]:
                st.warning(f"Needs a human ({u['reason']}): {u['event']['description'][:80]}")
            if not S.intake["applied"] and not S.intake["unresolved"]:
                st.info("No actionable events found in these reports.")

        if S.diff:
            st.subheader("What changed")
            st.dataframe(pd.DataFrame(S.diff), hide_index=True)
        with st.expander("Agent activity log", expanded=False):
            st.code("\n".join(S.history) or "(empty)")

# ----------------------------------------------------------------------- map
with left:
    m = folium.Map(location=[hospitals["lat"].mean(), hospitals["lon"].mean()], zoom_start=13)

    amb_now = S.amb if S.amb is not None else base_ambulances
    for r in hospitals.itertuples():
        free = int(((amb_now["home_hospital_id"] == r.hospital_id) & (amb_now["status"] == "available")).sum())
        folium.Marker([r.lat, r.lon], tooltip=f"{r.name} | free ambulances: {free}",
                      icon=folium.Icon(color="blue", icon="plus-sign")).add_to(m)

    if S.epicenter:
        folium.Marker(list(S.epicenter), tooltip="Epicenter",
                      icon=folium.Icon(color="red", icon="warning-sign")).add_to(m)

    ev = S.event
    if ev:
        folium.Circle(ev["epicenter"], radius=ev["radius_km"] * 1000, color="red",
                      fill=True, fill_opacity=0.08).add_to(m)

        stretches = {}
        for c in S.closed:
            stretches.setdefault(c.get("group"), []).extend(c["coords"])
        for grp, pts in stretches.items():
            is_new = str(grp).startswith(("event", "report"))
            folium.PolyLine(pts, color="#8b0000" if is_new else "red", weight=7 if is_new else 5,
                            tooltip="New closure" if is_new else "Closed road").add_to(m)

        covered = {p["incident_id"] for p in (S.result["assignments"] if S.result else [])}
        for i in S.incidents:
            col = ("#d62728" if i["raw_damage"] >= 0.5 else "#ff7f0e" if i["raw_damage"] >= 0.3 else "#2ca02c")
            sev = f" | {i['severity']} (priority {i['priority']})" if "priority" in i else ""
            tag = "" if not S.result else (" | COVERED" if i["id"] in covered else " | NOT COVERED")
            folium.CircleMarker([i["lat"], i["lon"]], radius=8, color=col, fill=True, fill_opacity=0.9,
                                tooltip=f"{i['id']}: {i['report']} ({i['people_affected']} people){sev}{tag}"
                                ).add_to(m)

        if S.result:
            for k, p in enumerate(S.result["assignments"]):
                color = PALETTE[k % len(PALETTE)]
                folium.PolyLine(p["route"]["coords"], color=color, weight=4,
                                tooltip=f"{p['incident_id']} <- {p['ambulance_id']} ({p['minutes']} min)").add_to(m)
                h = hospitals[hospitals["name"] == p["from"]]
                if len(h):
                    folium.PolyLine([(h.iloc[0].lat, h.iloc[0].lon), p["route"]["coords"][0]],
                                    color=color, weight=3, dash_array="6").add_to(m)
                inc = next(i for i in S.incidents if i["id"] == p["incident_id"])
                folium.PolyLine([p["route"]["coords"][-1], (inc["lat"], inc["lon"])],
                                color=color, weight=3, dash_array="6").add_to(m)

    out_map = st_folium(m, height=700, width=None, returned_objects=["last_clicked"])
    if out_map and out_map.get("last_clicked"):
        click = (out_map["last_clicked"]["lat"], out_map["last_clicked"]["lng"])
        if click != S.epicenter:
            S.epicenter = click
            S.event, S.incidents, S.result, S.closed, S.diff, S.intake = None, None, None, [], [], None
            st.rerun()