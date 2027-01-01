"""Why each ambulance was sent, computed from the plan and the road network. No AI here.

The AI may reword these sentences (agents/explain_agent.py) but it never decides what the reason is.
Each fact is a key and its values, so that it can be written in every language without a translation by the AI.
"""
from simulation.fact_texts import write
from simulation.routing import nearest_ambulances, route

SAME = 0.005      # minutes: below this, two travel times are equal


def _closest_facts(p, options):
    out = [("closest", {"amb": p["ambulance_id"], "home": p["from"], "min": f"{p['minutes']:.1f}"})]
    other = next((o for o in options if o["home"] != p["from"]), None)
    if other:
        out.append(("next", {"home": other["home"], "min": f"{other['minutes']:.1f}"}))
    return out


def _slower_facts(iid, p, faster, sent_to, minutes_of, by_id, kept):
    """The ambulance is not the fastest one: say where the faster ones are, or that one was left unused."""
    out = [("arrives", {"amb": p["ambulance_id"], "home": p["from"], "min": f"{p['minutes']:.1f}"})]
    unused = next(((o, u) for o in faster for u in o["units"] if u not in sent_to), None)
    if unused:
        o, unit = unused
        out.append(("unused", {"amb": unit, "home": o["home"], "min": f"{o['minutes']:.1f}"}))
        out.append(("kept", {"amb": p["ambulance_id"]}) if kept else ("human", {}))
        return out
    o = faster[0]
    out.append(("busy", {"home": o["home"], "min": f"{o['minutes']:.1f}", "sent": [
        {"amb": u, "inc": sent_to[u]["incident_id"], "priority": by_id[sent_to[u]["incident_id"]].get("priority")}
        for u in o["units"]]}))
    swaps = []
    for f in faster:
        for u in f["units"]:
            other = sent_to[u]
            back = minutes_of[other["incident_id"]].get(p["from"])
            if back is not None:
                swaps.append((round(f["minutes"] + back - p["minutes"] - other["minutes"], 1), other["incident_id"]))
    if swaps:
        extra, other = min(swaps)
        if extra > 0:
            out.append(("swap_longer", {"min": extra}))
        elif extra < 0:
            out.append(("swap_shorter", {"inc": other, "min": -extra}))
    return out


def explain_plan(G, ambulances, incidents, closed_roads, plan, previous=()):
    """One entry per incident, most urgent first: {incident_id, status, ambulance_id, minutes,
    coded: [(key, values)], facts: [the same in English]}."""
    by_id = {i["id"]: i for i in incidents}
    plan_of = {p["incident_id"]: p for p in plan}
    sent_to = {p["ambulance_id"]: p for p in plan}
    before = {p["incident_id"]: p["ambulance_id"] for p in previous or ()}
    options = {i["id"]: nearest_ambulances(G, ambulances, i["node"], closed_roads, k=99) for i in incidents}
    minutes_of = {iid: {o["home"]: o["minutes"] for o in opts} for iid, opts in options.items()}

    out = []
    for i in sorted(incidents, key=lambda i: (i.get("priority", 99), i["id"])):
        iid, p = i["id"], plan_of.get(i["id"])
        entry = {"incident_id": iid, "status": "assigned", "ambulance_id": None, "minutes": None}
        if p:
            entry.update(ambulance_id=p["ambulance_id"], minutes=p["minutes"])
            faster = [o for o in options[iid] if o["minutes"] < p["minutes"] - SAME]
            facts = (_slower_facts(iid, p, faster, sent_to, minutes_of, by_id,
                                   before.get(iid) == p["ambulance_id"])
                     if faster else _closest_facts(p, options[iid]))
            usual = route(G, p["route"]["path"][0], i["node"])
            detour = round(p["minutes"] - usual["minutes"], 1) if usual else 0
            if detour >= 0.1:
                facts.insert(1, ("detour", {"amb": p["ambulance_id"], "min": f"{usual['minutes']:.1f}"}))     # next to its own trip
        elif not options[iid]:
            entry["status"] = "no_route"
            facts = [("no_route", {})]
        else:
            entry["status"] = "no_ambulance"
            facts = [("no_ambulance", {})]
            if any(u not in sent_to for o in options[iid] for u in o["units"]):
                facts = [("left_out", {})]
        out.append({**entry, "coded": facts, "facts": write(facts, "en")})
    return out
