# ResQAI: multi-agent earthquake response simulator (Marrakech)

Educational simulation. All casualties, ambulances and capacities are fictional.
Never use it for real emergencies. Map data (c) OpenStreetMap contributors (ODbL).

## What it does
Click a fictional earthquake on a real map. LLM agents assess the incidents, dispatch ambulances with tools
that query the real road network, and review the plan. A deterministic validator checks every hard rule, and a
Hungarian-algorithm solver is the reference and the fallback. New events (closed road, ambulance out of
service, free-text field reports in English, French, Arabic or Darija) trigger a replan that keeps the assignments
that are still valid. Principle: the LLM proposes and explains, plain code guarantees the rules.

## What the AI adds
- **Reading:** field reports as people write them, including Darija in Arabic or Latin letters. Each event is shown next to
  the words it came from, and next to what the keyword rules would have found in the same text. Code still checks every
  street, hospital and ambulance against the map.
- **Explaining:** `simulation/reasons.py` computes why each ambulance was sent (travel times, where the closer ambulances
  went, detours) and writes it in English, French, Arabic and Darija (`simulation/fact_texts.py`). On request, the AI makes
  these sentences flow, in one call per plan. Code rejects a text with a wrong number or id, or in the wrong language, and
  keeps the computed sentence. It does not check the style.

## Two scenarios (choose at the top of the app)
- **Scenario 1, single earthquake:** the workflow described above.
- **Scenario 2, multiple earthquakes:** a second earthquake starts while the waves of the first are still arriving.
  Eight fictional stations record both mixed together. `multiquake/detection.py` finds the arrivals, works out which
  wave belongs to which earthquake and locates each one from its own waves. Each earthquake then has its own
  incidents, plan, status and log. They share only what is physically shared: an ambulance sent to one is not
  offered to the other, and a closed road is closed for both. If the waves are too close to separate (a much weaker
  earthquake less than about 4 seconds after a strong one), the app says so instead of guessing.

## Setup
    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt       (requirements-lock.txt = exact versions we tested)
    copy .env.example .env                (set LLM_MODEL and your API key)

Change model for one terminal only, without editing `.env` (PowerShell, needs `GROQ_API_KEY` in `.env`):

    $env:LLM_PROVIDER="groq"; $env:LLM_MODEL="openai/gpt-oss-120b"     (or qwen/qwen3.8-27b)
    python -m scripts.test_llm            checks the key, structured output and tool calls

A dispatch run takes about 3 model calls: assessment, one call that assigns every ambulance, and the review.
Each rejected plan adds about 2. Free API plans allow only a few calls per minute.

## Run
    python -m pytest -q                   177 tests, no API key needed
    streamlit run ui/app.py               the app (turn off "Use LLM agents" to run offline)
    python -m scripts.test_language       reads and explains with the real model (7 calls)
    python -m scripts.evaluate --llm      evaluation -> results/summary.csv

In `results/summary.csv`, `fallback_%` and `replan_fallback_%` count every plan that came from the solver although the
LLM was asked, whether the agent crashed or its plans were invalid. `dispatch_failures` counts the crashes.

Schools, mosques, markets and other landmarks come from OpenStreetMap, in `data/landmarks.csv`
(`python scripts/landmarks_collect.py` refreshes it). An incident is placed at the landmark when a report names one.
Short names such as FST are in `data/landmarks_extra.csv`: add a line there when a place is not recognised.
Usual spellings of the best-known places ("jam3 lfna", "9asr lbahia") are in `data/famous_places.csv`. For these places and the
districts, a small spelling mistake is accepted when only one name fits, and the app says how it read the word.
Districts such as Guéliz are in `data/districts.csv`; they come last, and the app asks to confirm where exactly.

Arabic place names come from the map and from `data/names_ar.csv`; add a line there when a name is not recognised.

## Layout
data/ simulation/ multiquake/ agents/ graph/ ui/ scripts/ tests/ results/

`ui/app.py` composes the page. `scenario_single.py` and `scenario_multi.py` are the two screens, `map_view.py` and
`map_lines.py` draw the map, `components.py` holds the figures, tables and messages, `state.py` keeps widget values, and
`theme.py`, `style.css`, `icons/` (Lucide, ISC licence), `static/` (IBM Plex Sans, OFL licence) and `.streamlit/config.toml` hold the look. These files only show
results: every plan comes from `graph.workflow.run_pipeline`.
