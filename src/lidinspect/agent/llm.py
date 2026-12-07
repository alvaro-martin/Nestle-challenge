"""Optional LLM provider (OpenAI by default), resolved lazily from the environment.

OPENAI_API_KEY  -> OpenAI via langchain-openai (the key is read from the environment, or from a local
                   .env file if python-dotenv is installed; it is never printed or stored by this code)
LLM_MODEL       -> model id (default below)
LLM_PROVIDER    -> default "openai"; another LangChain provider works if its package is installed and
                   LLM_MODEL is set (it must read its own key from the environment)
No key or missing package -> None, and the agent runs in rules mode.
"""
import os
import re
from pathlib import Path

DEFAULT_PROVIDER = "openai"
# Cost-effective OpenAI model with tool calling. Model ids change; override with LLM_MODEL.
DEFAULT_MODELS = {"openai": "gpt-5.6-luna"}
ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv():
    """Load .env from the project root into the process environment (no override). Optional."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass


def llm_settings(env=None) -> dict:
    """Provider/model that would be used, and whether a key is present. Never exposes the key."""
    if env is None:
        _load_dotenv()
        env = os.environ
    provider = env.get("LLM_PROVIDER") or DEFAULT_PROVIDER
    return {"provider": provider,
            "model": env.get("LLM_MODEL") or DEFAULT_MODELS.get(provider),
            "has_key": bool(env.get("OPENAI_API_KEY")) if provider == "openai" else None}


def get_llm(env=None):
    """Return a LangChain chat model, or None when no usable key/package is configured.

    Passing `env` (a dict) skips .env loading, which keeps tests independent of the real environment.
    temperature is deliberately not set: reasoning-style OpenAI models reject non-default values.
    """
    cfg = llm_settings(env)
    env = os.environ if env is None else env
    if not cfg["model"] or (cfg["provider"] == "openai" and not cfg["has_key"]):
        return None
    kwargs = {"api_key": env["OPENAI_API_KEY"]} if cfg["provider"] == "openai" else {}
    try:
        from langchain.chat_models import init_chat_model
        return init_chat_model(cfg["model"], model_provider=cfg["provider"], **kwargs)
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
