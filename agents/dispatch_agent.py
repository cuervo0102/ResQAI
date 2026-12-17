import json
from simulation.routing import nearest_ambulances, route

SYSTEM = """You are the Dispatch Agent in an educational earthquake-response SIMULATION (fictional data).
Your job: assign ONE free ambulance to each incident, most urgent first.

Rules:
- Each ambulance can serve only one incident, each incident gets one ambulance.
- Work in priority order (priority 1 first). If ambulances run short, the least urgent incidents stay uncovered.
- Prefer the hospital with the lowest travel time, but do not give up a closer ambulance that a more urgent
  incident clearly needs.
- Some assignments may already be dispatched and still valid. Keep them: ambulances are already driving.
  Only use unassign when the change saves clearly more than 2 minutes or fixes a problem.
- Use the tools: list_incidents, then nearest_units(incident_id) for each incident, then assign(incident_id, ambulance_id).
- If assign returns an error, fix it and try another ambulance. Do not invent ids.
- Stop with a short final message when every coverable incident is assigned."""


def seed_from_previous(G, free, by_id, closed_roads, previous):
    """Keeps earlier assignments that are still valid (incident exists, ambulance free, route open)."""
    plan, used = {}, {}
    for p in previous or []:
        iid, aid = p["incident_id"], p["ambulance_id"]
        if iid not in by_id or aid not in free.index or aid in used or iid in plan:
            continue
        r = route(G, free.loc[aid, "node"], by_id[iid]["node"], closed_roads)
        if r:
            plan[iid] = {"incident_id": iid, "ambulance_id": aid, "from": free.loc[aid, "hospital_name"],
                         "minutes": r["minutes"], "route": r}
            used[aid] = iid
    return plan, used


def llm_dispatch(G, ambulances, incidents, closed_roads, feedback="", unreachable_ids=(),
                 max_rounds=14, verbose=False, previous=None):
    """Tool-calling dispatch. Returns (plan, note). Raises on failure so the caller can fall back."""
    from langchain_core.tools import tool
    from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
    from llm import get_llm

    free = ambulances[ambulances["status"] == "available"].set_index("ambulance_id")
    by_id = {i["id"]: i for i in incidents}
    unreachable = set(unreachable_ids)
    plan, used = seed_from_previous(G, free, by_id, closed_roads, previous)
    kept = {iid: p["ambulance_id"] for iid, p in plan.items()}
    near_cache = {}

    def _near(iid):
        if iid not in near_cache:
            near_cache[iid] = nearest_ambulances(G, ambulances, by_id[iid]["node"], closed_roads, k=99)
        return near_cache[iid]

    @tool
    def list_incidents() -> str:
        """List all incidents ordered by priority (1 = most urgent) with severity, people affected and the ambulance already assigned, if any."""
        rows = [{"id": i["id"], "priority": i.get("priority"), "severity": i.get("severity"),
                 "people_affected": i["people_affected"], "report": i["report"],
                 "reachable": i["id"] not in unreachable,
                 "assigned_to": plan[i["id"]]["ambulance_id"] if i["id"] in plan else None}
                for i in sorted(incidents, key=lambda x: x.get("priority", 99))]
        return json.dumps(rows)

    @tool
    def nearest_units(incident_id: str) -> str:
        """For one incident, list the nearest hospitals that still have free ambulances, with travel minutes and free ambulance ids."""
        if incident_id not in by_id:
            return "error: unknown incident id"
        rows = []
        for r in _near(incident_id):
            units = [u for u in r["units"] if u not in used]
            if units:
                rows.append({"hospital": r["home"], "minutes": r["minutes"], "free_ambulance_ids": units})
        rows = rows[:4]
        return json.dumps(rows) if rows else "no free ambulance can reach this incident"

    @tool
    def assign(incident_id: str, ambulance_id: str) -> str:
        """Assign one free ambulance to one incident. Returns an error message if the assignment is not allowed."""
        if incident_id not in by_id:
            return "error: unknown incident id"
        if incident_id in plan:
            return f"error: {incident_id} already has {plan[incident_id]['ambulance_id']} (use unassign first)"
        if ambulance_id not in free.index:
            return "error: ambulance is unknown or not available"
        if ambulance_id in used:
            return f"error: {ambulance_id} is already assigned to {used[ambulance_id]}"
        r = route(G, free.loc[ambulance_id, "node"], by_id[incident_id]["node"], closed_roads)
        if not r:
            return "error: no route from this ambulance to the incident"
        plan[incident_id] = {"incident_id": incident_id, "ambulance_id": ambulance_id,
                             "from": free.loc[ambulance_id, "hospital_name"],
                             "minutes": r["minutes"], "route": r}
        used[ambulance_id] = incident_id
        return f"ok: {ambulance_id} -> {incident_id} in {r['minutes']} min"

    @tool
    def unassign(incident_id: str) -> str:
        """Remove the ambulance assigned to an incident so it can be reused elsewhere."""
        p = plan.pop(incident_id, None)
        if not p:
            return "error: that incident has no assignment"
        used.pop(p["ambulance_id"], None)
        return f"ok: {p['ambulance_id']} is free again"

    tools = [list_incidents, nearest_units, assign, unassign]
    tool_map = {t.name: t for t in tools}

    task = (f"There are {len(incidents)} incidents and {len(free)} free ambulances.\n"
            f"Unreachable incidents (skip them): {sorted(unreachable) or 'none'}.\n")
    if kept:
        task += (f"\nAlready dispatched and still valid (kept unless a change is clearly better): "
                 f"{json.dumps(kept)}\n")
    if feedback:
        task += ("\nYour previous plan was REJECTED by the validator/critic. Fix these points:\n"
                 f"{feedback}\n")
    task += "\nBegin."

    llm = get_llm().bind_tools(tools)
    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=task)]
    calls = 0
    for rounds in range(1, max_rounds + 1):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            calls += 1
            out = tool_map[tc["name"]].invoke(tc["args"]) if tc["name"] in tool_map else "error: unknown tool"
            if verbose:
                print(f"  tool {tc['name']}({tc['args']}) -> {str(out)[:90]}")
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"], name=tc["name"]))

    if not plan:
        raise RuntimeError("the model produced no assignments")
    result = sorted(plan.values(), key=lambda p: p["incident_id"])
    return result, (f"LLM tool-calling agent ({rounds} model rounds, {calls} tool calls, "
                    f"{len(kept)} earlier assignments kept)")