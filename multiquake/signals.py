"""Scenario 2: fictional seismic stations and the mixed ground-motion signal of several earthquakes.

Every station records the SUM of all earthquakes, so the signals really overlap. Nothing in the traces says
which wave belongs to which earthquake; working that out is the job of multiquake/detection.py.
Simplified physics: constant wave speeds, fixed depth, one short decaying pulse per P and S arrival.
"""
import math

import numpy as np

CENTER = (31.6295, -7.9811)          # centre of the road network
MAX_EPICENTER_KM = 9.0               # epicentres further away are outside the simulated area
VP, VS = 6.0, 3.46                   # km/s
DEPTH_KM = 8.0
RATE = 100                           # samples per second
NOISE = 0.02
PHASES = {"P": {"speed": VP, "gain": 0.0, "freq": 6.0}, "S": {"speed": VS, "gain": 0.3, "freq": 4.0}}
DECAY_S = 0.35                       # how fast a pulse fades

# (east km, north km) from CENTER; fictional positions
STATIONS = {"ST1": (4, 18), "ST2": (32, 25), "ST3": (24, -5), "ST4": (30, -42),
            "ST5": (-6, -20), "ST6": (-45, -24), "ST7": (-25, 6), "ST8": (-22, 44)}
STATION_XY = np.array(list(STATIONS.values()), float)


def to_xy(lat, lon):
    return ((lon - CENTER[1]) * 111.195 * math.cos(math.radians(CENTER[0])), (lat - CENTER[0]) * 111.195)


def to_latlon(x, y):
    return (CENTER[0] + y / 111.195, CENTER[1] + x / (111.195 * math.cos(math.radians(CENTER[0]))))


def in_area(lat, lon):
    return math.hypot(*to_xy(lat, lon)) <= MAX_EPICENTER_KM


def distances(x, y):
    """Source-to-station distance in km, for scalars or arrays of positions (last axis = station)."""
    dx = np.asarray(x)[..., None] - STATION_XY[:, 0]
    dy = np.asarray(y)[..., None] - STATION_XY[:, 1]
    return np.sqrt(dx ** 2 + dy ** 2 + DEPTH_KM ** 2)


def log_amplitude(magnitude, dist_km, phase):
    return magnitude - 5.0 - 1.5 * np.log10(dist_km / 40.0) + PHASES[phase]["gain"]


def record(sources, seed=7):
    """sources: [{lat, lon, magnitude, time}]. Returns {time, traces (stations x samples)}."""
    rng = np.random.default_rng(seed)
    duration = max(s["time"] for s in sources) + 22.0
    t = np.arange(0, duration, 1 / RATE)
    traces = rng.normal(0, NOISE, (len(STATIONS), len(t)))
    for s in sources:
        dist = distances(*to_xy(s["lat"], s["lon"]))
        for name, ph in PHASES.items():
            for k, r in enumerate(dist):
                dt = t - (s["time"] + r / ph["speed"])
                amp = 10 ** log_amplitude(s["magnitude"], r, name) * rng.uniform(0.9, 1.1)
                on = dt >= 0
                traces[k, on] += amp * np.exp(-dt[on] / DECAY_S) * np.cos(2 * np.pi * ph["freq"] * dt[on])
    return {"time": t, "traces": traces}
