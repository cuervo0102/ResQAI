"""Draws routes and closed roads so that every line on the map is continuous.

Three things used to make lines look broken: routes sharing a street hid each other, the links to the
hospital and the incident were separate dashed pieces, and a closed stretch could jump over a gap.
"""
import folium


def continuous(points):
    """The same points without consecutive duplicates (a zero-length piece breaks nothing but draws a dot)."""
    out = []
    for p in points:
        p = (float(p[0]), float(p[1]))
        if not out or p != out[-1]:
            out.append(p)
    return out


def full_route(route_coords, hospital=None, incident=None):
    """One unbroken line: hospital marker -> road route -> incident marker."""
    pts = list(route_coords)
    if hospital is not None:
        pts = [hospital] + pts
    if incident is not None:
        pts = pts + [incident]
    return continuous(pts)


def closed_stretches(closed_roads):
    """[(group, points)]: pieces of a group are joined only where they really touch."""
    lines, last = [], {}
    for c in closed_roads:
        grp, line = c.get("group"), last.get(c.get("group"))
        coords = [tuple(p) for p in c["coords"]]
        if not coords:
            continue
        if line is not None and line[-1] == coords[0]:
            line.extend(coords[1:])
        else:
            line = list(coords)
            last[grp] = line
            lines.append((grp, line))
    return lines


def _segments(points):
    return {frozenset(((round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6))))
            for a, b in zip(points[:-1], points[1:])}


def assign_lanes(lines):
    """Lane per line: two lines of different colours that share a street never get the same lane."""
    segs = [_segments(line["points"]) for line in lines]
    lanes = [0] * len(lines)
    done = []
    for i in sorted(range(len(lines)), key=lambda k: -len(segs[k])):
        taken = {lanes[j] for j in done if lines[j]["color"] != lines[i]["color"] and segs[i] & segs[j]}
        lanes[i] = next(n for n in range(len(lines) + 1) if n not in taken)
        done.append(i)
    return lanes


def shared_runs(k, lines, lanes):
    """The parts of line k that need a wider stripe because a line of a lower lane is drawn on top of it."""
    if lanes[k] == 0:
        return []
    above = set().union(*(_segments(o["points"]) for n, o in enumerate(lines) if lanes[n] < lanes[k]))
    runs, pts = [], lines[k]["points"]
    for a, b in zip(pts[:-1], pts[1:]):
        if not _segments([a, b]) & above:
            continue
        if runs and runs[-1][-1] == a:
            runs[-1].append(b)
        else:
            runs.append([a, b])
    return runs


def add_routes(m, lines, base=4, step=5, casing="#ffffff"):
    """lines: [{points, color, tooltip}]. Every route has the same width; only where routes share a street
    the lower ones are widened, so all colours stay visible as stripes."""
    lines = [line for line in lines if len(line["points"]) > 1]
    lanes = assign_lanes(lines)
    strokes = []                                          # lowest stripe first
    for k in sorted(range(len(lines)), key=lambda n: -lanes[n]):
        strokes += [(run, base + step * lanes[k], lines[k]) for run in shared_runs(k, lines, lanes)]
        strokes.append((lines[k]["points"], base, lines[k]))
    # smooth_factor=0: Leaflet must not simplify lines differently, or shared streets drift apart
    common = {"smooth_factor": 0, "line_cap": "round", "line_join": "round", "opacity": 1}
    for pts, width, _ in strokes:
        folium.PolyLine(pts, color=casing, weight=width + 3, **common).add_to(m)
    for pts, width, line in strokes:
        folium.PolyLine(pts, color=line["color"], weight=width, tooltip=line["tooltip"], **common).add_to(m)


def add_closed_roads(m, closed_roads, label="", color="red", new_edge="#d9a441"):
    for grp, pts in closed_stretches(closed_roads):
        is_new = str(grp).startswith(("event", "report"))
        tip = ("New closure" if is_new else "Closed road") + label
        common = {"smooth_factor": 0, "line_cap": "butt", "opacity": 1, "tooltip": tip}
        if is_new:                                         # closed after the earthquake: an extra outline
            folium.PolyLine(pts, color=new_edge, weight=12, **common).add_to(m)
        folium.PolyLine(pts, color=color, weight=7, **common).add_to(m)
        folium.PolyLine(pts, color="#ffffff", weight=2, **common).add_to(m)
