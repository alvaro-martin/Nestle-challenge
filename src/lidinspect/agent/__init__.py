"""AI agent over the inspection database: deterministic analysis tools, a LangGraph
workflow (detect -> investigate -> recommend -> report) and a Q&A mode.

LLM use is optional: without an API key everything runs in rules mode.
Heavy imports (langchain, langgraph) happen lazily so rules mode works without them.
"""
from .context import Context  # noqa: F401
