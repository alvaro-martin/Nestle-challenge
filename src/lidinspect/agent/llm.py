"""Optional LLM provider, resolved lazily from the environment (never from code).

ANTHROPIC_API_KEY -> Anthropic (default model claude-sonnet-5-5)
OPENAI_API_KEY    -> OpenAI (needs LLM_MODEL and the langchain-openai package)
LLM_PROVIDER / LLM_MODEL override the choice. No key or missing package -> None (rules mode).
"""
import os
import re

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5"}


def get_llm(env=None):
    """Return a LangChain chat model, or None when no usable key/package is configured."""
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER") or (
        "anthropic" if env.get("ANTHROPIC_API_KEY") else "openai" if env.get("OPENAI_API_KEY") else None)
    if not provider:
        return None
    model = env.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    if not model:
        return None
    try:
        from langchain.chat_models import init_chat_model
        return init_chat_model(model, model_provider=provider, temperature=0)
    except Exception:  # missing package or key problem: fall back to rules mode
        return None


def text_of(content) -> str:
    """Message content can be a string or a list of blocks (Anthropic)."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")


def _collect(obj, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)
    elif isinstance(obj, str):
        out.extend(float(m) for m in _NUM.findall(obj))


def unverified_numbers(text: str, evidence) -> list:
    """Numbers in `text` that cannot be traced to `evidence` (nested JSON-like data).

    A number is accepted if it equals an evidence value after rounding to the digits shown, or
    the value as a percentage, in grams, or within 0.6% relative. Small integers (<= 10) are
    ignored (list numbers, "3 sections"). Used to reject LLM text that invents figures.
    """
    vals = []
    _collect(evidence, vals)
    allowed = set()
    for v in vals:
        allowed.update({v, v * 100, v * 1000})
    bad = []
    for m in _NUM.findall(text):
        x = float(m)
        if abs(x) <= 10 and x == int(x):
            continue
        d = len(m.split(".")[1]) if "." in m else 0
        ok = any(round(a, d) == x or (a and abs(a - x) / abs(a) <= 0.006) or abs(a - x) < 0.5 * 10 ** -d + 1e-9
                 for a in allowed)
        if not ok:
            bad.append(m)
    return bad
