"""Protocol selection for task APIs that expose OpenAI and OpenRouter variants."""

from typing import Any, Literal
from urllib.parse import urlsplit

type Api = Literal["openai", "openrouter"]


def resolve_api(base_url: str, explicit: Any = "auto") -> Api:
    """An explicit task override wins; otherwise recognize OpenRouter by host."""
    if explicit not in ("auto", "openai", "openrouter"):
        raise ValueError("api must be auto / openai / openrouter")
    if explicit != "auto":
        return explicit
    host = (urlsplit(base_url).hostname or "").lower()
    return "openrouter" if "openrouter" in host else "openai"
