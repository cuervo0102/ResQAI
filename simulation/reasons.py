"""Why each ambulance was sent, computed from the plan and the road network. No AI here.

The AI may reword these sentences (agents/explain_agent.py) but it never decides what the reason is.
"""
from simulation.routing import nearest_ambulances, route

SAME = 0.005      # minutes: below this, two travel times are equal


def _closest_sentence(p, options):
    text = f"{p['ambulance_id']} from {p['from']} is the fastest available choice, {p['minutes']:.1f} min away."
    other = next((o for o in options if o["home"] != p["from"]), None)
    if other:
        text += f" The next hospital with an available ambulance, {other['home']}, is {other['minutes']:.1f} min away."
    return [text]


def _slower_sentences(iid, p, faster, sent_to, minutes_of, by_id, kept):
    """The ambulance is not the fastest one: say where the faster ones are, or that one was left unused."""
    out = [f"{p['ambulance_id']} from {p['from']} arrives in {p['minutes']:.1f} min."]
    unused = next(((o, u) for o in faster for u in o["units"] if u not in sent_to), None)
    if unused:
        o, unit = unused
        out.append(f"{unit} from {o['home']} is faster, {o['minutes']:.1f} min, and is still free.")
        if kept:
            out.append(f"{p['ambulance_id']} was already on its way, so the new plan kept it.")
        else:
            out.append("A human may prefer it.")
        return out
    o = faster[0]
    busy = [f"{u} to {sent_to[u]['incident_id']} (priority {by_id[sent_to[u]['incident_id']].get('priority')})"
            for u in o["units"]]
    out.append(f"{o['home']} is closer, {o['minutes']:.1f} min, but all its available ambulances are assigned: "
               f"{', '.join(busy)}.")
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
            out.append(f"Exchanging ambulances with another incident would add at least {extra} min of travel in total.")
        elif extra < 0:
            out.append(f"Exchanging ambulances with {other} would save {-extra} min of travel in total.")
    return out


def explain_plan(G, ambulances, incidents, closed_roads, plan, previous=()):
    """One entry per incident, most urgent first: {incident_id, status, ambulance_id, minutes, facts: [sentence]}."""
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
            facts = (_slower_sentences(iid, p, faster, sent_to, minutes_of, by_id,
                                       before.get(iid) == p["ambulance_id"])
                     if faster else _closest_sentence(p, options[iid]))
            usual = route(G, p["route"]["path"][0], i["node"])
            detour = round(p["minutes"] - usual["minutes"], 1) if usual else 0
            if detour >= 0.1:
                facts.append(f"Closed roads make this trip longer: without them it would take {usual['minutes']:.1f} min.")
        elif not options[iid]:
            entry["status"] = "no_route"
            facts = ["No available ambulance has an open route to this incident, so human coordinators must take over."]
        else:
            entry["status"] = "no_ambulance"
            facts = ["No ambulance could be given to this incident: the ambulances that can reach it are assigned "
                     "to other incidents."]
            if any(u not in sent_to for o in options[iid] for u in o["units"]):
                facts = ["This incident has no ambulance although one that can reach it is still free."]
        out.append({**entry, "facts": facts})
    return out
