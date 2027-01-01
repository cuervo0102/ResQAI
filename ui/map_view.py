"""The map of both scenarios.

The base map never changes, so Streamlit keeps it (and the user's zoom and position). Everything that moves is in one
layer, which is replaced after each step.
"""
from html import escape

import folium
import streamlit as st
from streamlit_folium import st_folium

from ui.components import html, severity
from ui.map_lines import add_closed_roads, add_routes
from ui.theme import AMBER, INK, RED, SEVERITY, SURFACE

HEIGHT = 640
# Only the background images are darkened; markers and lines keep their colours.
MAP_CSS = f"""<style>
@font-face {{ font-family: "IBM Plex Sans"; src: url("/app/static/plex-400.woff2"); font-weight: 400; }}
@font-face {{ font-family: "IBM Plex Sans"; src: url("/app/static/plex-600.woff2"); font-weight: 600; }}
body {{ margin: 0; }}
.leaflet-container {{ background: {SURFACE}; font-family: "IBM Plex Sans", sans-serif; }}
.leaflet-tile-pane {{ filter: invert(1) hue-rotate(180deg) brightness(.95) contrast(.82) saturate(.4); }}
.leaflet-bar a, .leaflet-bar a:hover {{ background: #22272c; color: {INK}; border-color: #2f363d; }}
.leaflet-container .leaflet-control-attribution {{ background: #1b1f23cc; color: #aab3bb; font-size: 11px; }}
.leaflet-control-attribution a {{ color: #aab3bb; font-size: 11px; }}
.leaflet-tooltip {{ background: #22272c; color: {INK}; border: 1px solid #3a424a; border-radius: 6px;
  box-shadow: 0 2px 8px #0006; font-size: 13px; line-height: 1.45; padding: 6px 9px; }}
.leaflet-tooltip b {{ font-weight: 600; }}
.leaflet-tooltip::before {{ display: none; }}
.leaflet-interactive:focus-visible {{ outline: 2px solid {INK}; }}
</style>"""


def _tip(head, *lines):
    return folium.Tooltip("<br>".join([f"<b>{escape(head)}</b>"] + [escape(str(x)) for x in lines if x]), sticky=False)


def _icon(body, size):
    return folium.DivIcon(icon_size=(size, size), icon_anchor=(size // 2, size // 2), class_name="rq",
                          html=f'<svg width="{size}" height="{size}" viewBox="-15 -15 30 30">{body}</svg>')


SHAPE = {"high": '<path d="M0-10 10 0 0 10-10 0Z" {}/>', "medium": '<path d="M0-9 10 8H-10Z" {}/>',
         "low": '<circle r="7.5" {}/>'}


class MapLayer:
    """Collects what is drawn now, then shows it. Call the methods in drawing order, lowest first."""

    def __init__(self, hospitals):
        self.hospitals = hospitals
        self.layer = folium.FeatureGroup(name="now")

    def area(self, center, radius_km, color=RED):
        folium.Circle(list(center), radius=radius_km * 1000, color=color, weight=1.5, fill=True, fill_opacity=0.07,
                      interactive=False).add_to(self.layer)

    def closed(self, closed_roads, label=""):
        add_closed_roads(self.layer, closed_roads, label=label, color=RED, new_edge=AMBER)

    def routes(self, lines, selected=None):
        """lines: [{incident, points, color, tooltip}]"""
        for line in lines:
            if line["incident"] == selected and len(line["points"]) > 1:
                folium.PolyLine(line["points"], color=INK, weight=15, opacity=0.4, smooth_factor=0,
                                interactive=False).add_to(self.layer)
        add_routes(self.layer, lines, casing="#0d0f11")

    def hospital_markers(self, free):
        """free: ambulances still at the hospital, by hospital id"""
        for r in self.hospitals.itertuples():
            n = free.get(r.hospital_id, 0)
            body = (f'<rect x="-9" y="-9" width="18" height="18" rx="4" fill="{"#dfe5ea" if n else "#8a949d"}" '
                    'stroke="#0d0f11" stroke-width="1.5"/><path d="M-3.5-5V5M3.5-5V5M-3.5 0H3.5" stroke="#1b1f23" '
                    'stroke-width="2.2" fill="none"/>')
            folium.Marker([r.lat, r.lon], icon=_icon(body, 28),
                          tooltip=_tip(r.name, f"Free ambulances: {n}")).add_to(self.layer)

    def epicenter(self, pos, name="Epicenter", color=RED, letter=""):
        inner = (f'<text y="4.5" text-anchor="middle" font="600" font-size="13" font-weight="700" fill="#fff">{letter}'
                 '</text>' if letter else '<path d="M-5 0H5M0-5V5" stroke="#fff" stroke-width="2"/>')
        body = (f'<circle r="13" fill="none" stroke="{color}" stroke-width="1.6"/>'
                f'<circle r="9" fill="{color}" stroke="#fff" stroke-width="1.6"/>{inner}')
        folium.Marker(list(pos), icon=_icon(body, 36), tooltip=_tip(name, f"{pos[0]:.4f}, {pos[1]:.4f}"),
                      z_index_offset=400).add_to(self.layer)

    def incidents(self, incidents, out, selected=None, edge="#0d0f11"):
        plan = {p["incident_id"]: p for p in out["assignments"]} if out else {}
        for i in incidents:
            sev, p, on = severity(i), plan.get(i["id"]), i["id"] == selected
            body = SHAPE[sev].format(f'fill="{SEVERITY[sev]}" stroke="{edge}" stroke-width="2"')
            if out and not p:
                body += f'<circle r="13" fill="none" stroke="{INK}" stroke-width="1.6" stroke-dasharray="3.5 3"/>'
            if on:
                body += f'<circle r="13.5" fill="none" stroke="{INK}" stroke-width="2.6"/>'
            state = ("" if not out else f"{p['ambulance_id']} from {p['from']}, {p['minutes']} min" if p else
                     "Not covered: no route found" if i["id"] in out["escalations"] else
                     "Not covered: no ambulance left")
            rank = f", priority {i['priority']}" if "priority" in i else " (from the damage score)"
            folium.Marker([i["lat"], i["lon"]], icon=_icon(body, 38 if on else 30), z_index_offset=1000 if on else 500,
                          tooltip=_tip(i["id"], i["report"], f"{sev.capitalize()} severity{rank}",
                                       f"{i['people_affected']} people affected", state)).add_to(self.layer)

    def show(self, key):
        """Returns (place clicked on the empty map, object clicked). Each is None when nothing new was clicked."""
        m = folium.Map(location=[self.hospitals["lat"].mean(), self.hospitals["lon"].mean()], zoom_start=13)
        m.get_root().header.add_child(folium.Element(MAP_CSS))
        got = st_folium(m, height=HEIGHT, width=None, key=key, feature_group_to_add=self.layer, returned_objects=[
            "last_clicked", "last_object_clicked", "last_object_clicked_count"]) or {}
        seen = st.session_state.setdefault(f"{key}_seen", {})
        place, thing = got.get("last_clicked"), got.get("last_object_clicked")
        place = (place["lat"], place["lng"]) if place else None
        thing = (thing["lat"], thing["lng"], got.get("last_object_clicked_count")) if thing else None
        new_place = place if place and place != seen.get("place") else None
        new_thing = thing[:2] if thing and thing != seen.get("thing") else None
        seen.update(place=place, thing=thing)
        return new_place, new_thing


def incident_at(incidents, pos):
    """Id of the incident drawn at a clicked position, or None."""
    return next((i["id"] for i in incidents if abs(i["lat"] - pos[0]) < 1e-6 and abs(i["lon"] - pos[1]) < 1e-6), None)


def legend(areas=None):
    """areas: {label: colour} of the earthquakes, when there is more than one."""
    quakes = "".join(f'<span><i class="k k-area" style="border-color:{c};background:{c}33"></i>{escape(n)}</span>'
                     for n, c in areas.items()) if areas else '<span><i class="k k-area"></i>Damage area</span>'
    html('<div class="lg"><span class="sev high">High severity</span><span class="sev medium">Medium</span>'
         '<span class="sev low">Low</span><span><i class="k k-un"></i>Not covered</span>'
         '<span><i class="k k-hosp" style="font-style:normal">H</i>Hospital</span>'
         f'<span><i class="k k-route"></i>Ambulance route</span>'
         '<span><i class="k k-closed"></i>Closed road</span>'
         f'<span><i class="k k-closed k-new"></i>Closed since</span>{quakes}</div>')
