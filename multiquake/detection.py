"""Scenario 2: finds how many earthquakes are in a mixed recording and which wave belongs to which one.

1. pick_arrivals: every sudden rise in a station's signal is a 'pick'; its origin is unknown.
2. associate: an earthquake is a place and a start time that explain picks at many stations at once. The best
   one is found, its picks are set aside, and the search repeats on what is left.
3. every pick is then given to the ONE earthquake that predicts it best, and each earthquake is located again
   from its own picks only. Leftover picks stay unassigned; they are never forced into an event.
"""
import numpy as np
from scipy.optimize import least_squares

from multiquake.signals import (CENTER, NOISE, PHASES, RATE, STATIONS, distances, log_amplitude, to_latlon)

TOLERANCE_S = 0.12                   # a pick matches an earthquake if it is this close to the predicted time
MIN_PICKS, MIN_STATIONS = 9, 6       # of 16 possible (8 stations x P and S); fewer could be a coincidence
NAMES = list(STATIONS)


def pick_arrivals(recording, jump=2.2, min_gap=0.25):
    """[{station, time, amplitude}] where the signal suddenly becomes stronger than just before."""
    t, picks = recording["time"], []
    n_after, n_before = int(0.06 * RATE), int(0.25 * RATE)
    for k, trace in enumerate(recording["traces"]):
        a = np.abs(trace)
        after = np.lib.stride_tricks.sliding_window_view(np.pad(a, (0, n_after - 1)), n_after).max(axis=1)
        before = np.lib.stride_tricks.sliding_window_view(np.pad(a, (n_before, 0)), n_before).max(axis=1)[:len(a)]
        ratio = after / np.maximum(before, 4 * NOISE)
        hot = np.flatnonzero((ratio > jump) & (after > 6 * NOISE))
        last = -10.0
        for group in np.split(hot, np.flatnonzero(np.diff(hot) > 1) + 1):
            if not len(group):
                continue
            onset = group[-1]            # the window's last hot start sits on the arrival itself
            if t[onset] - last < min_gap:
                continue
            last = t[onset]
            picks.append({"station": NAMES[k], "time": float(t[onset]), "amplitude": float(after[onset])})
    return picks


def _arrays(picks):
    return (np.array([NAMES.index(p["station"]) for p in picks]), np.array([p["time"] for p in picks]))


def _best_hypothesis(picks):
    """Grid search over places; the winner is the (x, y, start time) that explains the most picks."""
    st, tm = _arrays(picks)
    axis = np.arange(-10, 10.01, 0.5)
    gx, gy = (g.ravel() for g in np.meshgrid(axis, axis))
    dist = distances(gx, gy)
    # if this pick were a P (or S) wave from that place, when did the earthquake start?
    starts = np.concatenate([tm - dist[:, st] / ph["speed"] for ph in PHASES.values()], axis=1)
    starts.sort(axis=1)
    best = (0, None)
    for g in range(len(gx)):
        s = starts[g]
        hi = np.searchsorted(s, s + 2.5 * TOLERANCE_S, side="right")
        i = int(np.argmax(hi - np.arange(len(s))))
        n = int(hi[i] - i)
        spread = float(s[hi[i] - 1] - s[i])
        if best[1] is None or (n, -spread) > best[0]:
            best = ((n, -spread), np.array([gx[g], gy[g], float(np.mean(s[i:hi[i]]))]))
    return best[1]


def _match(picks, origins, tol):
    """{event index: {(station, phase): pick index}}; a pick goes to at most one earthquake."""
    options = []
    for e, (x, y, t0) in enumerate(origins):
        dist = distances(x, y)
        for name, ph in PHASES.items():
            for i, p in enumerate(picks):
                k = NAMES.index(p["station"])
                miss = abs(p["time"] - (t0 + dist[k] / ph["speed"]))
                if miss <= tol:
                    options.append((miss, i, e, (p["station"], name)))
    used, out = set(), {e: {} for e in range(len(origins))}
    for _, i, e, slot in sorted(options):
        if i not in used and slot not in out[e]:
            used.add(i)
            out[e][slot] = i
    return out


def _locate(picks, slots, start):
    k = np.array([NAMES.index(s) for s, _ in slots])
    v = np.array([PHASES[ph]["speed"] for _, ph in slots])
    t = np.array([picks[i]["time"] for i in slots.values()])

    def miss(q):
        return q[2] + distances(q[0], q[1])[k] / v - t
    return least_squares(miss, start, loss="soft_l1", f_scale=0.03).x


def _enough(slots):
    return len(slots) >= MIN_PICKS and len({s for s, _ in slots}) >= MIN_STATIONS


def _magnitude(picks, slots, origin):
    dist = distances(origin[0], origin[1])
    return float(np.median([np.log10(picks[i]["amplitude"]) - log_amplitude(0.0, dist[NAMES.index(s)], ph)
                            for (s, ph), i in slots.items()]))


def detect_events(recording, max_events=2):
    """Returns {events (by start time), picks}. Each pick carries 'event' (index or None) and 'phase'."""
    picks = pick_arrivals(recording)
    origins, left = [], list(range(len(picks)))
    while len(origins) < max_events and len(left) >= MIN_PICKS:
        sub = [picks[i] for i in left]
        origin = _best_hypothesis(sub)
        for tol in (4 * TOLERANCE_S, 2 * TOLERANCE_S, TOLERANCE_S):
            slots = _match(sub, [origin], tol)[0]
            if len(slots) < 4:
                break
            origin = _locate(sub, slots, origin)
        slots = _match(sub, [origin], TOLERANCE_S)[0]
        if not _enough(slots):
            break
        origins.append(origin)
        taken = set(slots.values())
        left = [i for n, i in enumerate(left) if n not in taken]

    match = _match(picks, origins, TOLERANCE_S)
    for _ in range(2):                                    # each event is located from its own picks only
        origins = [_locate(picks, match[e], o) if len(match[e]) >= 4 else o for e, o in enumerate(origins)]
        match = _match(picks, origins, TOLERANCE_S)

    events = []
    for e in sorted(range(len(origins)), key=lambda n: origins[n][2]):
        if not _enough(match[e]):
            continue
        x, y, t0 = origins[e]
        lat, lon = to_latlon(x, y)
        for (_, phase), i in match[e].items():
            picks[i].update(event=len(events), phase=phase)
        events.append({"lat": float(lat), "lon": float(lon), "time": float(t0),
                       "magnitude": round(_magnitude(picks, match[e], origins[e]), 1),
                       "n_picks": len(match[e]), "n_stations": len({s for s, _ in match[e]})})
    for p in picks:
        p.setdefault("event", None)
        p.setdefault("phase", None)
    return {"events": events, "picks": picks}
