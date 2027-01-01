import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from simulation.resolve import edge_name_index
from simulation.world import load_world
from ui import components as ui
from ui import scenario_multi, scenario_single
from ui.state import ai_setup, keep
from ui.theme import apply_theme

st.set_page_config(page_title="ResQAI", layout="wide")
apply_theme()


@st.cache_resource(show_spinner="Loading the road network...")
def get_world():
    return load_world()


G, hospitals, base_ambulances = get_world()


@st.cache_resource(show_spinner=False)
def get_idx():
    return edge_name_index(G)


SCENARIOS = {"Scenario 1: Single earthquake": scenario_single, "Scenario 2: Multiple earthquakes": scenario_multi}
keep({"scenario": list(SCENARIOS)[0], **scenario_single.WIDGETS, **scenario_multi.WIDGETS})

screen = SCENARIOS[st.session_state["scenario"]]
with st.container(key="header", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    ui.brand(screen.status(), ai_setup())
    with st.container(horizontal=True, vertical_alignment="center", width="content", key="header_actions"):
        st.segmented_control("Scenario", list(SCENARIOS), key="scenario", required=True, label_visibility="collapsed",
                             format_func=lambda s: s.split(": ")[1])
        if st.button("Reset scenario", key="reset", type="tertiary", disabled=not screen.started(),
                     help="Clears the earthquake, the plan and the log of this scenario"):
            screen.reset()
            st.rerun()

screen.render(G, hospitals, base_ambulances, get_idx)
ui.footer(G.number_of_nodes(), len(hospitals))
