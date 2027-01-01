"""Interface-only state: what the widgets remember, and what is set up on this computer."""
import os
import traceback

import streamlit as st

KEY_OF = {"gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY"), "groq": ("GROQ_API_KEY",),
          "openai": ("OPENAI_API_KEY",), "anthropic": ("ANTHROPIC_API_KEY",), "ollama": ()}


def keep(defaults):
    """Streamlit forgets a widget that is not on screen; writing its value back keeps it between steps."""
    for key, value in defaults.items():
        st.session_state[key] = st.session_state.get(key, value)


def pick(key, options, wanted=None):
    """Sets a choice widget to 'wanted', or to the first option when its current value no longer exists."""
    if wanted in options:
        st.session_state[key] = wanted
    elif st.session_state.get(key) not in options:
        st.session_state[key] = options[0]


def ai_setup():
    """(is set up, model name). Reads the same settings as llm.py; it does not call the provider."""
    import llm  # noqa: F401  (loads .env)
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model = os.getenv("LLM_MODEL") or ("qwen2.5:3b" if provider == "ollama" else "")
    keys = KEY_OF.get(provider)
    has_key = keys is not None and (not keys or any(
        os.getenv(k) and not os.getenv(k).startswith("your-key") for k in keys))
    return bool(has_key and model and not model.startswith("put-a-")), model


def attempt(work):
    """(result, error text). A crash is shown to the user and printed in the terminal; it never looks like success."""
    try:
        return work(), ""
    except Exception as e:
        traceback.print_exc()
        return None, f"{type(e).__name__}: {str(e)[:200]}"
