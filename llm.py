import os
from dotenv import load_dotenv

load_dotenv()

# Groq's free plan refuses a Qwen request that could write more than 1000 tokens. Our longest answer is about 800.
QWEN_MAX_TOKENS = 950


def _provider():
    return os.getenv("LLM_PROVIDER", "gemini").lower()


def get_structured_llm(schema):
    """LLM whose answer must follow a Pydantic schema."""
    if _provider() == "groq":       # its models often skip the forced tool call used by default
        return get_llm().with_structured_output(schema, method="json_schema", strict=True)
    return get_llm().with_structured_output(schema)


def get_llm():
    """One place to switch model: set LLM_PROVIDER and LLM_MODEL in .env."""
    provider = _provider()
    model = os.getenv("LLM_MODEL")
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0)
    if provider == "groq":
        from langchain_groq import ChatGroq
        cap = QWEN_MAX_TOKENS if (model or "").startswith("qwen/") else None
        return ChatGroq(model=model, temperature=0, max_tokens=cap)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or "qwen2.5:3b", temperature=0)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
