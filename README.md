# ResQAI: multi-agent earthquake response simulator (Marrakech)

Educational simulation. All casualties, ambulances and capacities are fictional.
Never use it for real emergencies. Map data (c) OpenStreetMap contributors (ODbL).

## What it does
Click a fictional earthquake on a real map. LLM agents assess the incidents, dispatch ambulances with tools
that query the real road network, and review the plan. A deterministic validator checks every hard rule, and a
Hungarian-algorithm solver is the reference and the fallback. New events (closed road, ambulance out of
service, free-text field reports in English, French or Arabic) trigger a replan that keeps the assignments
that are still valid. Principle: the LLM proposes and explains, plain code guarantees the rules.

## Setup
    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt       (requirements-lock.txt = exact versions we tested)
    copy .env.example .env                (set LLM_MODEL and your API key)

## Run
    python -m pytest -q                   37 tests, no API key needed
    streamlit run ui/app.py               the app (untick "Use LLM agents" to run offline)
    python -m scripts.evaluate --llm      evaluation -> results/summary.csv

## Layout
data/ simulation/ agents/ graph/ ui/ scripts/ tests/ results/
