"""Pieces of the page. They only display what the simulation returned; they never compute a plan.

Every text that comes from a report, a model or the map goes through escape(): it is shown, never run.
"""
import re
from html import escape

import streamlit as st

from agents.explain_agent import LANGUAGES, explain, overview_facts
from simulation.fact_texts import write
from graph.workflow import MAX_RETRIES
from ui.state import ai_setup, attempt
from ui.theme import ROUTES


def html(body):
    st.html(body)


def title(text, detail=""):
    html(f'<div class="ttl"><b>{escape(text)}</b><span>{escape(detail)}</span></div>')


def hint(text):
    html(f'<div class="hint">{escape(text)}</div>')


NOTE_ICON = {"ok": "circle-check", "warn": "triangle-alert", "bad": "circle-x", "info": "info"}


def note(kind, head, text="", items=()):
    head = re.sub(r"[\w-]*INC-\d+", r'<span class="nb">\g<0></span>', escape(head))      # an id never breaks in two
    lines = "".join(f'<li dir="auto">{escape(str(i))}</li>' for i in items)
    html(f'<div class="note {kind}" role="status"><i class="ic ic-{NOTE_ICON[kind]}"></i><div>'
         f'{f"<b>{head}</b>" if head else ""}{escape(text)}{f"<ul>{lines}</ul>" if lines else ""}</div></div>')


def facts(rows):
    """rows: [(label, value, small text)]"""
    html('<div class="facts">' + "".join(
        f"<div><span>{escape(a)}</span><strong>{escape(str(b))}</strong><em>{escape(c)}</em></div>"
        for a, b, c in rows) + "</div>")


# ------------------------------------------------------------------------------------------- header
def brand(status, ai):
    kind, text = status
    ready, model = ai
    html('<div class="hd"><span class="hd-name"><i class="ic ic-activity"></i>ResQAI</span>'
         '<span class="hd-sub" title="Casualties, ambulances and capacities are fictional">Disaster response '
         f'simulation</span><span class="state {kind}" role="status">{escape(text)}</span>'
         f'<span class="hd-ai">AI model <b>{escape(model) if ready else "not set up"}</b></span></div>')


def footer(n_junctions, n_hospitals):
    hint("Educational simulation. All casualties, ambulances and capacities are fictional. Never use it for real "
         f"emergencies. Marrakech road network: {n_junctions:,} junctions, {n_hospitals} hospitals. "
         "Map data © OpenStreetMap contributors.")


def ai_hint(on, ready):
    if on and not ready:
        hint("No AI model is set up in .env, so the solver or the keyword rules will do this step.")


# ------------------------------------------------------------------------------------------- key figures
def kpi_strip(incidents, closed, fleet, results):
    """incidents: None before an earthquake. fleet: the ambulances now. results: the plans made so far."""
    sent = {p["ambulance_id"] for r in results for p in r["assignments"]}
    working = set(fleet.loc[fleet["status"] == "available", "ambulance_id"])
    out_of_service = len(fleet) - len(working)
    free = len(working - sent)
    tiles = []

    def tile(label, value, small="", kind="", bar=None):
        meter = "" if bar is None else f'<i class="bar"><i style="width:{100 * bar:.0f}%"></i></i>'
        tiles.append(f'<div class="kpi {"off" if value == "–" else kind}"><span>{label}</span>'
                     f'<strong>{value}</strong><em>{small}</em>{meter}</div>')

    if incidents is None:                                   # nothing has happened yet: only what is ready
        tile("Ambulances ready", free, f"of {len(fleet)} in the fleet")
        tile("Out of service", out_of_service, "ambulances")
        tile("Hospitals with ambulances ready", fleet.loc[fleet["status"] == "available", "home_hospital_id"].nunique(),
             f"of {fleet['home_hospital_id'].nunique()}")
        html(f'<div class="kpis idle">{"".join(tiles)}</div>')
        return

    n, levels = len(incidents), [severity(i) for i in incidents]
    tile("Incidents", n, " ".join(f'<b class="sev {s}">{levels.count(s)}</b>' for s in ("high", "medium", "low")
                                  if s in levels))
    planned = sum(len(r["incidents"]) for r in results)
    if results:
        cut = sum(len(r["escalations"]) for r in results)
        covered = sum(len(r["assignments"]) for r in results)
        minutes = round(sum(r["metrics"]["total_minutes"] for r in results), 1)
        tile("Reachable", planned - cut, f"{n - planned} not checked yet" if n > planned else "a route was found")
        tile("Unreachable", cut, "no route found" if cut else "none", "bad" if cut else "")
    else:
        tile("Reachable", "–", "after dispatch")
        tile("Unreachable", "–", "after dispatch")
    tile("Ambulances free", free, f"{out_of_service} out of service" if out_of_service else f"of {len(fleet)}",
         "warn" if not free else "")
    tile("Dispatched", len(sent) if results else "–", "ambulances" if results else "after dispatch")
    tile("Closed roads", len({c.get("group") for c in closed}), "stretches")
    if results and planned:
        kind = "ok" if covered == planned and all(r["approved"] for r in results) else "warn"
        tile("Coverage", f"{covered}/{planned}", f"{round(100 * covered / planned)}% of incidents", kind,
             covered / planned)
        tile("Travel time", f"{minutes}<small>min</small>",
             f"{round(minutes / covered, 1)} min per ambulance" if covered else "")
    else:
        tile("Coverage", "–", "after dispatch")
        tile("Travel time", "–", "after dispatch")
    html(f'<div class="kpis">{"".join(tiles)}</div>')


# ------------------------------------------------------------------------------------------- dispatch result
def uncovered(out):
    """(ids without any route, ids left because no ambulance could be spared)."""
    covered = {p["incident_id"] for p in out["assignments"]}
    cut = list(out["escalations"])
    return cut, [i["id"] for i in out["incidents"] if i["id"] not in covered and i["id"] not in cut]


def plan_status(out):
    """(colour, short text) of a plan. Only the validator's verdict can make it a success."""
    if not out["approved"]:
        return "bad", "Plan not approved"
    left = sum(map(len, uncovered(out)))
    return ("warn", f"Plan approved, {left} not covered") if left else ("ok", "Plan approved")


def dispatch_result(out, used_ai):
    n, k = len(out["incidents"]), len(out["assignments"])
    cut, short = uncovered(out)
    if not out["approved"]:
        note("bad", "Plan not approved", "The validator found problems. Do not treat this as a usable plan.",
             out.get("validation_errors") or ["The plan is too slow compared with the reference solver."])
    elif cut or short:
        note("warn", f"Plan approved, {k} of {n} incidents covered", "The assignments are valid, but some incidents "
             "have no ambulance.")
    else:
        note("ok", "Plan approved", f"All {n} incidents have an ambulance.")

    if out.get("used_fallback"):
        note("warn", "The AI did not make this plan", out["fallback_reason"])
    if cut:
        note("warn", "No route found, pass to human coordinators: " + ", ".join(cut),
             "ResQAI found no open route under its rules. It uses main roads only and never drives against a one-way "
             "street, so a local team may still get through.")
    if short:
        note("warn", "No ambulance left for: " + ", ".join(short))

    mine, ref = out["metrics"], out["baseline_metrics"]
    by_ai = used_ai and not out.get("used_fallback")
    if by_ai:
        gap = round(mine["total_minutes"] - ref["total_minutes"], 1)
        same = ref["assigned"] == mine["assigned"]
        small = ("same as the plan" if not gap else f"plan is {abs(gap)} min {'slower' if gap > 0 else 'faster'}"
                 ) if same else f"covers {ref['assigned']} incidents"
    else:
        small = "this plan is the solver's"
    facts([("Made by", "AI agents" if by_ai else "Solver", ""),
           ("Attempts", out["iteration"], f"of {MAX_RETRIES} allowed"),
           ("Total travel", f"{mine['total_minutes']} min", ""),
           ("Reference solver", f"{(ref if by_ai else mine)['total_minutes']} min", small)])

    fb = out["critic_feedback"]
    rejected = out.get("used_fallback") and "failed validation" in out.get("fallback_reason", "")
    if fb.get("summary"):
        note("info", "Review of the rejected AI plan" if rejected else "Plan review", fb["summary"])
    if fb.get("efficiency_note") and not rejected:
        note("warn", "Slower than the reference", fb["efficiency_note"])


# ------------------------------------------------------------------------------------------- tables
def severity(i):
    """The assessed severity; before the assessment, the level of the damage score (same limits as the rules)."""
    return i.get("severity") or ("high" if i["raw_damage"] >= 0.5 else "medium" if i["raw_damage"] >= 0.3 else "low")


def _table(head, rows):
    cells = "".join(f'<th scope="col" class="{c}">{h}</th>' for h, c in head)
    html(f'<div class="tbl" tabindex="0"><table><thead><tr>{cells}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def incident_table(incidents, out, selected=None, color=None):
    """One row per incident, most urgent first, with the ambulance that was sent. color: one colour for all routes."""
    plan = {p["incident_id"]: (k, p) for k, p in enumerate(out["assignments"])} if out else {}
    cut = set(out["escalations"]) if out else set()
    longest = max([p["minutes"] for _, p in plan.values()] + [0.1])
    rows = []
    for i in sorted(incidents, key=lambda i: (i.get("priority", 0), i["id"])):
        k, p = plan.get(i["id"], (None, None))
        if p:
            line = color or ROUTES[k % len(ROUTES)]
            state = '<span class="st-ok">Assigned</span>'
            sent = (f'<td class="id"><i class="sw" style="background:{line}"></i>{escape(p["ambulance_id"])}</td>'
                    f'<td>{escape(p["from"])}</td><td class="num"><span class="len"><i style="width:{100 * p["minutes"] / longest:.0f}%"></i>'
                    f'</span>{p["minutes"]:.1f}</td>')
        else:
            state = ("Awaiting dispatch" if not out else '<span class="st-bad">No route found</span>'
                     if i["id"] in cut else '<span class="st-warn">No ambulance left</span>')
            sent = '<td class="dim">–</td><td class="dim">–</td><td class="num dim">–</td>'
        sev = severity(i)
        rows.append(f'<tr class="{"sel" if i["id"] == selected else ""}"><td class="num">{i.get("priority", "–")}</td>'
                    f'<td class="id">{escape(i["id"])}</td><td><span class="sev {sev}">{sev.capitalize()}</span></td>'
                    f'<td class="num">{i["people_affected"]}</td><td>{state}</td>{sent}</tr>')
    _table([("Priority", "num"), ("Incident", ""), ("Severity", ""), ("People", "num"), ("Status", ""),
            ("Ambulance", ""), ("From", ""), ("Minutes", "num")], rows)


def incident_card(i, p, out):
    sev = severity(i)
    html(f'<div class="ttl"><b>{escape(i["id"])}</b><span class="sev {sev}">{sev.capitalize()} severity, '
         f'priority {i.get("priority", "–")}</span></div>'
         f'<div class="hint" dir="auto">{escape(i["report"])}</div>')
    facts([("People affected", i["people_affected"], ""), ("Damage score", i["raw_damage"], "0 to 1"),
           ("Ambulance", p["ambulance_id"] if p else "None", p["from"] if p else
            "no route found" if i["id"] in out["escalations"] else "no ambulance left"),
           ("Arrives in", f"{p['minutes']} min" if p else "–", "")])


def plan_numbers(out):
    return {"covered": len(out["assignments"]), "incidents": len(out["incidents"]),
            "minutes": out["metrics"]["total_minutes"]}


def changes(what, before, out, diff):
    """before: plan_numbers() of the plan that was replaced."""
    now = plan_numbers(out)
    title("What changed", what)
    facts([("Coverage", f"{before['covered']}/{before['incidents']} → {now['covered']}/{now['incidents']}", ""),
           ("Total travel", f"{before['minutes']} → {now['minutes']} min", ""),
           ("Incidents changed", len(diff), "")])
    if not diff:
        hint("The plan was computed again and every assignment stayed the same.")
        return
    tone = {"now uncovered": "st-bad", "newly covered": "st-ok"}
    _table([("Incident", ""), ("Change", ""), ("Before", ""), ("After", ""), ("Detail", "")], [
        f'<tr><td class="id">{escape(d["incident"])}</td><td class="{tone.get(d["change"], "")}">'
        f'{escape(d["change"].capitalize())}</td><td class="dim">{escape(d["before"])}</td>'
        f'<td>{escape(d["after"])}</td><td class="dim">{escape(d["detail"])}</td></tr>' for d in diff])


# ------------------------------------------------------------------------------------------- field reports
READER = {"llm": "Read by the AI model. It can misread a report, so check the result.",
          "fallback": "The AI model was not available, so keyword rules read the reports.",
          "rules": "Read by keyword rules."}
EVENT = {"road_closed": "Road closed", "ambulance_unavailable": "Ambulance out of service",
         "new_incident": "New incident", "no_action": "Nothing to act on"}


def intake_result(intake):
    title("Result of the reports")
    hint(READER.get(intake["source"], intake["source"]))
    if intake["applied"]:
        note("ok", "Applied to the simulation", items=[a[:1].upper() + a[1:] for a in intake["applied"]])
    if intake["unresolved"]:
        note("warn", "Needs a human, not applied",
             items=[f"{u['event']['description'][:80]} ({u['reason']})" for u in intake["unresolved"]])
    if not intake["applied"] and not intake["unresolved"]:
        note("info", "", "No actionable events found in these reports.")
    if any(e["type"] == "new_incident" for e in intake["events"]):
        hint("The damage score of a new incident is estimated from the number of people; the report does not state it. "
             "When no number is given, ResQAI assumes 3 people.")
    if intake["events"]:
        hint("What was understood, sentence by sentence, is shown under the incidents.")


SPOKEN = {"en": "English", "fr": "French", "ar": "Arabic", "darija": "Darija"}
OUTCOME = {"applied": ("st-ok", "Applied"), "human": ("st-warn", "Needs a human"), "none": ("dim", "Nothing to do")}


def reading(intake):
    """Each event next to the words it came from, and what the code did with it."""
    ai = intake["source"] == "llm"
    title("What the AI understood" if ai else "What the keyword rules understood",
          "The AI reads, code checks every street, hospital and ambulance against the map" if ai else "")
    rows = []
    for e, quote, done in zip(intake["events"], intake["quotes"], intake["outcomes"]):
        cls, label = OUTCOME[done["status"]]
        words = (f'<q dir="auto">{escape(quote)}</q>' if quote else '<span class="dim">No exact quote given</span>')
        detail = done["text"][:1].upper() + done["text"][1:]
        rows.append(f'<tr><td class="said">{words}</td><td>{escape(SPOKEN.get(e["language"].lower(), "–"))}</td>'
                    f'<td><b>{EVENT.get(e["type"], escape(e["type"]))}</b><p dir="auto">{escape(e["description"]) if ai else ""}</p></td>'
                    f'<td><span class="{cls}">{label}</span><p dir="auto">{escape(detail)}</p></td></tr>')
    if rows:
        _table([("In the report", ""), ("Language", ""), ("Understood as", ""), ("Result", "")], rows)
    if intake.get("rules") is not None:
        a, r = len(intake["applied"]), intake["rules"]
        note("info", f"With the AI: {a} change{'' if a == 1 else 's'} applied. Keyword rules on the same text: {len(r)}.",
             "" if r else "Without the AI, nothing in this text would have reached the plan.",
             items=[x[:1].upper() + x[1:] for x in r])


# ------------------------------------------------------------------------------------------- why this ambulance
LANGUAGE_NAMES = {"en": "English", "fr": "Français", "ar": "العربية", "darija": "الدارجة"}


def reasons(out, key, selected=None):
    """Why each ambulance was sent. Code writes the facts in every language; the AI makes them flow."""
    title("Why each ambulance was sent", "Computed from travel times, priorities and closed roads")
    lang = st.segmented_control("Language of the explanation", list(LANGUAGES), key=key, required=True,
                                format_func=LANGUAGE_NAMES.get, label_visibility="collapsed")
    told = out.setdefault("explained", {}).get(lang)            # kept with the plan: a new plan has none
    if lang != "en" and not told:
        ready = ai_setup()[0]
        if not ready:
            hint("No AI model is set up in .env, so only the computed sentences are available.")
        if st.button(f"Explain with the AI in {LANGUAGE_NAMES[lang]}", key=f"{key}_go", disabled=not ready,
                     help="One AI call for the whole plan"):
            with st.spinner("The AI is writing the explanation...", show_time=True):
                got, error = attempt(lambda: explain(out, lang))
            if got:
                out["explained"][lang] = got
                st.rerun()
            note("warn", "The AI could not explain the plan, here are the computed facts", error)
    if told:
        written, overview = told["items"], told["overview"]
    else:
        written = {} if lang == "en" else {r["incident_id"]: " ".join(write(r["coded"], lang)) for r in out["reasons"]}
        overview = overview_facts(out, lang)
    side = "rtl" if lang in ("ar", "darija") else "ltr"         # "auto" fails: Arabic sentences can start with "AMB-001"
    incidents = {i["id"]: i for i in out["incidents"]}
    rows = []
    for r in out["reasons"]:
        iid, facts = r["incident_id"], " ".join(r["facts"])
        sev = severity(incidents[iid])
        text = (f'<p dir="{side}">{escape(written[iid])}</p><p class="src">{escape(facts)}</p>' if iid in written
                else f"<p>{escape(facts)}</p>")
        rows.append(f'<div class="{"sel" if iid == selected else ""}"><div><b>{escape(iid)}</b>'
                    f'<span class="sev {sev}">{sev.capitalize()}</span></div><div>{text}</div></div>')
    html(f'<div class="hint" dir="{side}">{escape(overview)}</div><div class="why">{"".join(rows)}</div>')
    if told:
        hint("Written by the AI from the computed facts. Code checked the numbers, the ids and the language, but not the style.")
        if told["rejected"]:
            hint("Computed sentences, because the AI text failed the check: " + ", ".join(told["rejected"]) + ".")


def activity_log(lines, label="Agent activity log"):
    with st.expander(label):
        st.code("\n".join(lines) or "(empty)", language=None, wrap_lines=True)
