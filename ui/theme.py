"""Look of the interface: the colours shared by the map and the page, the icons and the style sheet."""
import re
from pathlib import Path
from urllib.parse import quote

import streamlit as st

HERE = Path(__file__).resolve().parent

# A colour always has one meaning. ui/style.css uses the same values.
RED, AMBER, TEAL, GREY = "#e0695f", "#d9a441", "#45b3a2", "#9aa4ad"
INK, SURFACE = "#f1f3f5", "#181b1e"

SEVERITY = {"high": RED, "medium": AMBER, "low": GREY}
QUAKE = {"A": "#3987e5", "B": "#d55181"}     # checked for colour-blind readers on the dark surface
UNKNOWN = "#8a949d"
# One colour per route. None of them is a severity colour.
ROUTES = ["#5aa9e6", "#a78bfa", "#e58fc0", "#59c9d6", "#7f95f0", "#c4a3e8",
          "#8fc7f2", "#c77fb0", "#6fb3c4", "#9fa8da", "#b7c6e0", "#8d7bd6"]


@st.cache_resource
def _css():
    css = (HERE / "style.css").read_text(encoding="utf-8")
    for svg in sorted((HERE / "icons").glob("*.svg")):          # an icon is a mask, so it takes the text colour
        body = re.sub(r"\s+", " ", re.sub(r"<!--.*?-->", "", svg.read_text(encoding="utf-8"), flags=re.S)).strip()
        css += f'\n.ic-{svg.stem}{{--ic:url("data:image/svg+xml,{quote(body)}")}}'
    return css


def apply_theme():
    st.html(f"<style>{_css()}</style>")
