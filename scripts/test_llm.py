import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel
from langchain_core.tools import tool
from llm import get_llm, get_structured_llm


class Answer(BaseModel):
    city: str
    country: str


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


llm = get_llm()

print("1. Plain call:", llm.invoke("Reply with the single word: ready").content)

print("2. Structured output:",
      get_structured_llm(Answer).invoke("Where is the Koutoubia mosque?"))

resp = llm.bind_tools([add]).invoke("What is 17 + 25? Use the add tool.")
print("3. Tool calls:", resp.tool_calls)
