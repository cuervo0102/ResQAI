from pydantic import BaseModel, ValidationError
from simulation.routing import nearest_ambulances, route

MAX_ROUNDS = 6        # safety limit on model calls; a normal plan takes 1 or 2
MAX_HOSPITALS = 4     # nearest hospitals shown per incident

SYSTEM = """You are the Dispatch Agent in an educational earthquake-response SIMULATION (fictional data).
Your job: assign ONE free ambulance to each incident, most urgent first.

Rules:
- Each ambulance can serve only one incident, each incident gets one ambulance.
- Work in priority order (priority 1 first). If ambulances run short, the least urgent incidents stay uncovered.
- Prefer the hospital with the lowest travel time, but do not give up a closer ambulance that a more urgent
  incident clearly needs.
- When several incidents use the same hospital, give each one a different ambulance id.
- Some assignments may already be dispatched and still valid. Keep them: ambulances are already driving.
  Only use unassign when the change saves clearly more than 2 minutes or fixes a problem.

How to work:
- The message lists every incident with its nearest hospitals and their free ambulances. Think about the whole
  plan first, then call assign_all ONCE with every assignment.
- If some assignments are refused, fix only those, again in a single assign_all call.
- nearest_units and unassign are only for problems. Do not invent ids.
- Stop with a short final message when every coverable incident is assigned."""


class Assignment(BaseModel):
    incident_id: str
    ambulance_id: str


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
                 max_rounds=MAX_ROUNDS, verbose=False, previous=None):
    """Tool-calling dispatch. Returns (plan, note). Raises on failure so the caller can fall back."""
    from langchain_core.tools import tool
    from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
    from llm import get_llm

    free = ambulances[ambulances["status"] == "available"].set_index("ambulance_id")
    by_id = {i["id"]: i for i in incidents}
    unreachable = set(unreachable_ids)
    plan, used = seed_from_previous(G, free, by_id, closed_roads, previous)
    kept = len(plan)
    near_cache = {}

    def _near(iid):
        if iid not in near_cache:
            near_cache[iid] = nearest_ambulances(G, ambulances, by_id[iid]["node"], closed_roads, k=99)
        return near_cache[iid]

    def _options(iid):
        """Nearest hospitals that still have a free ambulance for this incident, one per line."""
        rows = []
        for r in _near(iid):
            units = [u for u in r["units"] if u not in used]
            if units:
                rows.append(f"    {r['minutes']} min from {r['home']}: {', '.join(units)}")
        return "\n".join(rows[:MAX_HOSPITALS]) or "    no free ambulance can reach this incident"

    def _open_incidents():
        """Reachable incidents that still have no ambulance, most urgent first."""
        return [i["id"] for i in sorted(incidents, key=lambda x: x.get("priority", 99))
                if i["id"] not in unreachable and i["id"] not in plan]

    def _briefing():
        lines = []
        for i in sorted(incidents, key=lambda x: x.get("priority", 99)):
            if i["id"] in unreachable:
                continue
            lines.append(f"{i['id']}: priority {i.get('priority')}, {i.get('severity')}, "
                         f"{i['people_affected']} people, {i['report']}")
            if i["id"] in plan:
                p = plan[i["id"]]
                lines.append(f"    already dispatched: {p['ambulance_id']} from {p['from']}, {p['minutes']} min")
            else:
                lines.append(_options(i["id"]))
        return "\n".join(lines)

    @tool
    def nearest_units(incident_id: str) -> str:
        """For one incident, list the nearest hospitals that still have free ambulances, with travel minutes and free ambulance ids."""
        return _options(incident_id) if incident_id in by_id else "error: unknown incident id"

    def _assign(incident_id, ambulance_id):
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
    def assign_all(assignments: list[Assignment]) -> str:
        """Assign free ambulances to several incidents in one call. Each item is accepted or refused on its own, with the reason."""
        lines = []
        for a in assignments:
            res = _assign(a.incident_id, a.ambulance_id)
            if res.startswith("error") and a.incident_id in by_id and a.incident_id not in plan:
                res += f". Still free for {a.incident_id}:\n{_options(a.incident_id)}"
            lines.append(res)
        lines.append(f"Incidents without an ambulance: {', '.join(_open_incidents()) or 'none'}")
        return "\n".join(lines)

    @tool
    def unassign(incident_id: str) -> str:
        """Remove the ambulance assigned to an incident so it can be reused elsewhere."""
        p = plan.pop(incident_id, None)
        if not p:
            return "error: that incident has no assignment"
        used.pop(p["ambulance_id"], None)
        return f"ok: {p['ambulance_id']} is free again"

    tools = [assign_all, nearest_units, unassign]
    tool_map = {t.name: t for t in tools}

    task = (f"There are {len(incidents)} incidents and {len(free)} free ambulances.\n"
            f"Unreachable incidents (skip them): {sorted(unreachable) or 'none'}.\n")
    if feedback:
        task += ("\nYour previous plan was REJECTED by the validator/critic. Fix these points:\n"
                 f"{feedback}\n")
    task += f"\nIncidents, most urgent first:\n{_briefing()}\n\nBegin."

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
            try:
                out = tool_map[tc["name"]].invoke(tc["args"]) if tc["name"] in tool_map else "error: unknown tool"
            except ValidationError:
                out = "error: wrong arguments, follow the tool's schema"
            if verbose:
                print(f"  tool {tc['name']}({tc['args']}) -> {str(out)[:90]}")
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"], name=tc["name"]))
        if not _open_incidents() or len(used) == len(free):
            break                       # nothing left to assign: no need for another model call

    if not plan:
        raise RuntimeError("the model produced no assignments")
    result = sorted(plan.values(), key=lambda p: p["incident_id"])
    return result, (f"LLM tool-calling agent ({rounds} model rounds, {calls} tool calls, "
                    f"{kept} earlier assignments kept)")
