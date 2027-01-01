"""Provider settings in llm.py: no request is sent, so no API key is needed."""
import pytest

import llm
from simulation.schemas import Critique


class Recorder:
    def with_structured_output(self, schema, **kw):
        return schema, kw


@pytest.mark.parametrize("provider, options", [("gemini", {}), ("groq", {"method": "json_schema", "strict": True})])
def test_structured_answers_use_json_mode_only_on_groq(monkeypatch, provider, options):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setattr(llm, "get_llm", Recorder)
    assert llm.get_structured_llm(Critique) == (Critique, options)


def test_only_qwen_answers_are_capped(monkeypatch):
    pytest.importorskip("langchain_groq")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3.8-27b")
    assert llm.get_llm().max_tokens == llm.QWEN_MAX_TOKENS
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    assert llm.get_llm().max_tokens is None
