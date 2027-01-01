"""Scenario 1 screen: one earthquake. Place it, dispatch, change the situation, read field reports."""
import streamlit as st

from agents.intake_agent import apply_events, parse_reports, quoted, rule_based_parse
from graph.workflow import run_pipeline
from simulation.earthquake import damage_radius_km, generate_event
from simulation.events import close_road_on_route, diff_plans, set_unavailable
from ui import components as ui
from ui.map_lines import full_route
from ui.map_view import MapLayer, incident_at, legend
from ui.state import ai_setup, attempt, pick
from ui.theme import ROUTES

STEPS = ["Earthquake", "Dispatch", "Replan", "Reports"]
# widget values that must survive a change of step or scenario
WIDGETS = {"step": STEPS[0], "magnitude": 6.5, "llm_dispatch": True, "llm_replan": True, "llm_intake": True,
           "reports_text": "", "sel_incident": None, "explain_lang": "en"}
EXAMPLES = {
    "Français": "Ici équipe 3. Le boulevard Allal El Fassi est coupé, il y a des gravats partout. L'AMB-004 ne démarre "
                "plus. On parle aussi d'un immeuble fissuré vers la médina, mais personne ne l'a vu.",
    "العربية": "انهار مبنى قرب مصحة توبقال وهناك ستة أشخاص عالقون تحت الأنقاض. شارع يعقوب المنصور مقطوع بعد سقوط جدار.",
    "الدارجة": "السلام، شارع علال الفاسي مسدود، طاحو الحيطان فالطريق. واحد الدار طاحت حدا مستشفى ابن طفيل وكاينين شي خمسة "
               "د الناس محبوسين لداخل. لامبيلونص AMB-007 خسرات وما بقاتش خدامة.",
    "Darija, Latin letters": "Salam, tri9 Yacoub El Mansour msdouda b rdem. Kaynin 4 d nas m7bousin 7da Clinique Toubkal. "
                             "L'ambulance AMB-011 ma b9atch khdama.",
}
START = {"epicenter": None, "event": None, "incidents": None, "closed": [], "amb": None, "result": None, "diff": [],
         "history": [], "n_events": 0, "intake": None,
         "change": None,           # {what, before}: the last replan, for the "What changed" panel
         "used_ai": False, "error": "", "info": "", "goto": None}
S = st.session_state


def started():
    return S.get("epicenter") is not None


def reset():
    S.update(START)
    S.goto = STEPS[0]


def status():
    if S.get("result"):
        return ui.plan_status(S.result)
    if S.get("event"):
        return "warn", "Earthquake triggered, no plan yet"
    return ("", "Epicenter placed") if started() else ("", "Waiting for an epicenter")


def render(G, hospitals, base_ambulances, get_idx):
    for key, default in START.items():
        S.setdefault(key, default)
    if S.goto:
        S.step, S.goto = S.goto, None
    out = S.result
    plan = {p["incident_id"]: p for p in out["assignments"]} if out else {}
    if out:                       # covered incidents first, so that the default choice can be acted on
        pick("sel_incident", sorted(plan) + sorted(i["id"] for i in S.incidents if i["id"] not in plan),
             S.pop("want_incident", None))
    selected = S.sel_incident if out else None

    ui.kpi_strip(S.incidents, S.closed, S.amb if S.amb is not None else base_ambulances, [out] if out else [])
    with st.container(key="workspace"):
        left, right = st.columns([2.1, 1])
    with right, st.container(key="panel_controls"):
        st.segmented_control("Step", STEPS, key="step", required=True, label_visibility="collapsed", width="stretch")
        if S.error:
            ui.note("bad", "That step failed, nothing was changed", S.error)
        if S.info:
            ui.note("info", "", S.info)
        if S.step == "Earthquake":
            _earthquake(G, base_ambulances)
        elif not S.event:
            ui.hint("Trigger an earthquake first. The incidents and closed roads it causes will appear here.")
        elif S.step == "Dispatch":
            _dispatch(G)
        elif not out:
            ui.hint("Run the dispatch first. This step changes a plan that already exists.")
        elif S.step == "Replan":
            _replan(G, plan)
        else:
            _reports(G, hospitals, get_idx)
    with left:
        _map(hospitals, base_ambulances, selected)
        if S.incidents:
            with st.container(key="panel_incidents"):
                ui.title("Incidents and assignments", "Click an incident on the map to select it" if out else "")
                ui.incident_table(S.incidents, out, selected)
        if S.intake:
            with st.container(key="panel_reading"):
                ui.reading(S.intake)
        if out and out["reasons"]:
            with st.container(key="panel_reasons"):
                ui.reasons(out, "explain_lang", selected)
        if S.change:
            with st.container(key="panel_changes"):
                ui.changes(S.change["what"], S.change["before"], out, S.diff)
        if S.history:
            ui.activity_log(S.history)


# ------------------------------------------------------------------------------------------- the four steps
def _earthquake(G, base_ambulances):
    ui.title("Place the earthquake")
    if S.epicenter is None:
        ui.hint("Click the map to place the epicenter.")
    magnitude = st.slider("Magnitude", 5.0, 7.5, step=0.1, format="%.1f", key="magnitude")
    ui.facts([("Epicenter", f"{S.epicenter[0]:.4f}, {S.epicenter[1]:.4f}" if S.epicenter else "Not placed", ""),
              ("Damage radius", f"{damage_radius_km(magnitude):.1f} km", "")])
    if st.button("Trigger earthquake", key="trigger", type="primary", width="stretch", disabled=S.epicenter is None):
        ev = generate_event(G, S.epicenter, magnitude)
        S.event, S.incidents, S.closed = ev, ev["incidents"], list(ev["closed_roads"])
        S.amb, S.result, S.diff, S.history, S.n_events = base_ambulances.copy(), None, [], [], 0
        S.intake, S.change, S.error, S.info, S.goto = None, None, "", "", "Dispatch"
        st.rerun()
    if S.event:
        ui.hint(f"A magnitude {S.event['magnitude']:.1f} earthquake is active. Triggering again replaces it and its "
                "plan. To choose another epicenter, use Reset scenario.")


def _dispatch(G):
    ui.title("Send the ambulances", f"Magnitude {S.event['magnitude']:.1f}")
    if not S.incidents:
        ui.note("info", "No incidents", "The road network is outside the damage area. Reset the scenario and place the "
                "epicenter closer to the city.")
        return
    use_llm = st.toggle("Use LLM agents", key="llm_dispatch",
                        help="Off = offline solver, no API calls. On = the AI proposes a plan, code checks it.")
    ui.ai_hint(use_llm, ai_setup()[0])
    if st.button("Run dispatch again" if S.result else "Run dispatch", key="run", type="primary", width="stretch"):
        with st.spinner("Agents are working..." if use_llm else "The solver is working...", show_time=True):
            out, S.error = attempt(lambda: run_pipeline(G, S.amb, S.incidents, S.closed, use_llm=use_llm,
                                                        previous=None))
        if out:
            S.result, S.incidents, S.diff, S.history = out, out["incidents"], [], list(out["log"])
            S.used_ai, S.change = use_llm, None
        st.rerun()
    if S.result:
        ui.dispatch_result(S.result, S.used_ai)
    else:
        ui.hint(f"{len(S.incidents)} incidents are waiting. Each one gets at most one ambulance, the most urgent first.")


def _run_change(G, incidents, closed, amb, use_llm, what, log_title):
    """Plans again after a change. Nothing is stored if the solver crashes. True if a new plan was made."""
    old, S.info = S.result, ""
    with st.spinner("Replanning...", show_time=True):
        new, S.error = attempt(lambda: run_pipeline(G, amb, incidents, closed, use_llm=use_llm,
                                                    previous=old["assignments"]))
    if not new:
        return False
    S.closed, S.amb = closed, amb
    S.diff = diff_plans(old["assignments"], new["assignments"])
    S.result, S.incidents = new, new["incidents"]
    S.history = S.history + [f"--- {log_title} ---"] + new["log"]
    S.change, S.used_ai = {"what": what, "before": ui.plan_numbers(old)}, use_llm
    return True


def _replan(G, plan):
    ui.title("Change the situation")
    options = sorted(plan) + sorted(i["id"] for i in S.incidents if i["id"] not in plan)
    iid = st.selectbox("Incident", options, key="sel_incident")
    p = plan.get(iid)
    ui.incident_card(next(i for i in S.incidents if i["id"] == iid), p, S.result)
    use_llm = st.toggle("Use LLM agents when replanning", key="llm_replan",
                        help="Off = offline solver, no API calls.")
    ui.ai_hint(use_llm, ai_setup()[0])
    if not p:
        ui.hint("No ambulance is on its way to this incident, so there is no route or ambulance to change. "
                "Choose a covered incident.")
    if st.button("Close a road on its route", key="close_road", width="stretch", disabled=not p):
        S.n_events += 1
        road = close_road_on_route(G, p["route"], group=f"event-{S.n_events}", closed_roads=S.closed)
        if road:
            _run_change(G, S.incidents, S.closed + [road], S.amb, use_llm, f"Road closed on the route of {iid}",
                        f"EVENT {S.n_events}: road closed on the route of {iid}")
        else:
            S.error, S.info = "", "The ambulance is already next to the incident, so there is no road to close."
        st.rerun()
    if st.button(f"Take {p['ambulance_id']} out of service" if p else "Take the ambulance out of service",
                 key="take_out", width="stretch", disabled=not p):
        S.n_events += 1
        _run_change(G, S.incidents, S.closed, set_unavailable(S.amb, p["ambulance_id"]), use_llm,
                    f"{p['ambulance_id']} out of service", f"EVENT {S.n_events}: {p['ambulance_id']} out of service")
        st.rerun()
    if S.change:
        kind, text = ui.plan_status(S.result)
        n = f"{len(S.diff)} incident{'' if len(S.diff) == 1 else 's'} changed"
        ui.note(kind, text, f"{S.change['what']}. {n}, see What changed under the map.")
        if S.result.get("used_fallback"):
            ui.note("warn", "The AI did not make this plan", S.result["fallback_reason"])


def _reports(G, hospitals, get_idx):
    ui.title("Field reports", "English, French, Arabic or Darija")
    ui.hint("Write them as people send them, or try an example:")
    with st.container(horizontal=True, gap="small", key="examples"):
        for name, example in EXAMPLES.items():
            st.button(name, key=f"example_{name}", on_click=S.update, args=({"reports_text": example},))
    with st.form("reports", border=False):
        st.text_area("Paste field reports", height=140, key="reports_text", placeholder="e.g. The road Rue Ibn "
                     "Toumert is blocked by rubble. AMB-004 has broken down.")
        use_llm = st.toggle("Use the LLM to read the reports", key="llm_intake",
                            help="Off = keyword rules, which understand less.")
        ui.ai_hint(use_llm, ai_setup()[0])
        ui.hint("The plan is then computed again " + ("with" if S.llm_replan else "without")
                + " LLM agents, as set in Replan.")
        sent = st.form_submit_button("Process field reports", type="primary", width="stretch")
    text = S.reports_text
    if sent and not text.strip():
        ui.note("warn", "", "Write or paste at least one report first.")
    elif sent:
        def read():
            idx = get_idx()
            events, src = parse_reports(text, G, hospitals, S.amb, use_llm=use_llm, idx=idx)
            def outcome(evs):
                return apply_events(evs, G, hospitals, S.amb, S.closed, S.incidents, epicenter=S.epicenter, idx=idx)
            rules = (outcome(rule_based_parse(text, G, hospitals, S.amb, idx))["applied"]     # free: no model call
                     if src == "llm" else None)
            return events, src, outcome(events), rules
        with st.spinner("Reading the reports...", show_time=True):
            got, S.error = attempt(read)
        if got:
            events, src, res, rules = got
            done = not res["applied"] or _run_change(
                G, res["incidents"], res["closed"], res["ambulances"], S.llm_replan,
                "Field reports applied",
                f"FIELD REPORTS ({src}): {len(res['applied'])} applied, {len(res['unresolved'])} need a human")
            S.n_events += bool(res["applied"])
            S.intake = {"source": src, "applied": res["applied"], "unresolved": res["unresolved"],
                        "events": events, "outcomes": res["outcomes"], "quotes": [quoted(e, text) for e in events],
                        "rules": rules} if done else None
        st.rerun()
    if S.intake:
        ui.intake_result(S.intake)


# ------------------------------------------------------------------------------------------- map
def _map(hospitals, base_ambulances, selected):
    out, ev = S.result, S.event
    layer = MapLayer(hospitals)
    if ev:
        layer.area(ev["epicenter"], ev["radius_km"])
        layer.closed(S.closed)
        if out:
            inc_at = {i["id"]: (i["lat"], i["lon"]) for i in S.incidents}
            hosp_at = {h.name: (h.lat, h.lon) for h in hospitals.itertuples(index=False)}
            layer.routes([{
                "incident": p["incident_id"],
                "points": full_route(p["route"]["coords"], hosp_at.get(p["from"]), inc_at[p["incident_id"]]),
                "color": ROUTES[k % len(ROUTES)],
                "tooltip": f"{p['ambulance_id']} to {p['incident_id']}, {p['minutes']} min",
            } for k, p in enumerate(out["assignments"])], selected)

    amb = S.amb if S.amb is not None else base_ambulances
    sent = {p["ambulance_id"] for p in out["assignments"]} if out else set()
    free = amb[(amb["status"] == "available") & ~amb["ambulance_id"].isin(sent)]
    layer.hospital_markers(free["home_hospital_id"].value_counts().to_dict())
    if S.epicenter:
        layer.epicenter(S.epicenter)
    if ev:
        layer.incidents(S.incidents, out, selected)

    with st.container(key="panel_map", gap="small"):
        place, thing = layer.show("map")
        legend()
    if (place or thing) and not ev:            # once an earthquake exists, a click must not erase its plan
        S.epicenter = place or thing
        st.rerun()
    hit = incident_at(S.incidents, thing) if thing and out else None
    if hit and hit != selected:
        S.want_incident = hit
        st.rerun()
