"""Scenario 2: one independent record per detected earthquake, and the few things they physically share.

Independent per earthquake: detection, location, seismic picks, incidents, closures it caused, plan, results,
status and log. Shared, because there is only one city: an ambulance committed to one earthquake is not
offered to the other, and a road closed by either earthquake is closed for everybody.
The damage model and the dispatch pipeline are the existing ones, called once per earthquake.
"""
from dataclasses import dataclass, field

from graph.workflow import run_pipeline
from multiquake.detection import detect_events
from multiquake.signals import record
from simulation.earthquake import generate_event
from simulation.events import close_road_on_route, diff_plans, set_unavailable
from simulation.routing import _closed_set

FIRST_ORIGIN_S = 2.0                 # quiet recording before the first earthquake


@dataclass
class QuakeEvent:
    id: str
    detection: dict
    picks: list
    impact: dict
    incidents: list
    closed: list
    status: str = "detected"         # detected -> dispatched (or: needs attention) -> replanned
    result: dict | None = None
    diff: list = field(default_factory=list)
    log: list = field(default_factory=list)


class MultiQuakeSession:
    def __init__(self, G, ambulances, sources):
        """sources: [{lat, lon, magnitude, time}], used ONLY to create the mixed signal. Everything after
        that is based on what the detector finds in it."""
        self.G, self.fleet, self.sources = G, ambulances.copy(), sources
        self.recording = record(sources)
        found = detect_events(self.recording, max_events=len(sources))
        self.picks = found["picks"]
        self.n_changes = 0
        self.events = {}
        for n, d in enumerate(found["events"]):
            eid = "AB"[n]
            impact = generate_event(G, (d["lat"], d["lon"]), d["magnitude"], seed=42 + n)
            incidents = [{**i, "id": f"{eid}-{i['id']}", "event_id": eid} for i in impact["incidents"]]
            closed = [{**c, "group": f"{eid}-{c['group']}"} for c in impact["closed_roads"]]
            self.events[eid] = QuakeEvent(
                id=eid, detection=d, picks=[p for p in self.picks if p["event"] == n],
                impact=impact, incidents=incidents, closed=closed,
                log=[f"[Detection] earthquake {eid}: M{d['magnitude']}, {d['n_picks']} waves "
                     f"at {d['n_stations']} stations"])

    # ---------------------------------------------------------------- what the earthquakes share
    def all_closed(self):
        return [c for ev in self.events.values() for c in ev.closed]

    def committed(self, eid):
        """Ambulances already sent to the OTHER earthquakes."""
        return {p["ambulance_id"] for ev in self.events.values() if ev.id != eid and ev.result
                for p in ev.result["assignments"]}

    def ambulances_for(self, eid):
        amb = self.fleet.copy()
        amb.loc[amb["ambulance_id"].isin(self.committed(eid)), "status"] = "unavailable"
        return amb

    # ---------------------------------------------------------------- processing, one event at a time
    def dispatch(self, eid, use_llm=False, reason=None):
        ev = self.events[eid]
        old = ev.result["assignments"] if ev.result else []
        out = run_pipeline(self.G, self.ambulances_for(eid), ev.incidents, self.all_closed(),
                           use_llm=use_llm, previous=old)
        ev.diff = diff_plans(old, out["assignments"]) if ev.result else []
        ev.log += ([f"--- {reason} ---"] if reason else []) + out["log"]
        ev.status = ("needs attention" if not out["approved"] else "replanned" if ev.result else "dispatched")
        ev.result, ev.incidents = out, out["incidents"]

    def dispatch_all(self, use_llm=False):
        for eid in self.events:                          # in the order the earthquakes started
            if not self.events[eid].result:
                self.dispatch(eid, use_llm)

    def _broken(self, ev):
        """True if a plan uses a road that is now closed or an ambulance that is out of service."""
        if not ev.result:
            return False
        closed = _closed_set(self.all_closed())
        working = set(self.fleet.loc[self.fleet["status"] == "available", "ambulance_id"])
        return any(p["ambulance_id"] not in working
                   or any(e in closed for e in zip(p["route"]["path"][:-1], p["route"]["path"][1:]))
                   for p in ev.result["assignments"])

    def _replan_broken(self, use_llm, reason):
        hit = [eid for eid, ev in self.events.items() if self._broken(ev)]
        for eid, ev in self.events.items():
            if eid not in hit:
                ev.diff = []
        for eid in hit:
            self.dispatch(eid, use_llm, reason)
        return hit

    def close_road(self, eid, incident_id, use_llm=False):
        """Closes a road on that incident's route. Returns the replanned event ids, or None if impossible."""
        ev = self.events[eid]
        plan = next(p for p in ev.result["assignments"] if p["incident_id"] == incident_id)
        road = close_road_on_route(self.G, plan["route"], group=f"event-{eid}-{self.n_changes + 1}",
                                   closed_roads=self.all_closed())
        if not road:
            return None
        self.n_changes += 1
        ev.closed = ev.closed + [road]
        return self._replan_broken(use_llm, f"CHANGE {self.n_changes}: road closed on the route of {incident_id}")

    def take_out(self, ambulance_id, use_llm=False):
        self.n_changes += 1
        self.fleet = set_unavailable(self.fleet, ambulance_id)
        return self._replan_broken(use_llm, f"CHANGE {self.n_changes}: {ambulance_id} out of service")
