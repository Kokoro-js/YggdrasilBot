"""Protocol selection for task APIs that expose OpenAI, OpenRouter and Gemini variants."""

from typing import Any, Literal
from urllib.parse import urlsplit

type Api = Literal["openai", "openrouter", "google"]
type ImageApi = Literal["openai", "openrouter", "gemini"]

_GEMINI_ROOT_SUFFIXES = ("/v1beta/openai", "/v1/openai", "/v1beta", "/v1")


def gemini_root(base_url: str) -> str:
    """Strip optional API version / OpenAI-compat suffixes so the native v1beta path doesn't double up."""
    root = base_url.rstrip("/")
    for suffix in _GEMINI_ROOT_SUFFIXES:
        if root.endswith(suffix):
            return root[: -len(suffix)]
    return root


def is_gemini_host(base_url: str) -> bool:
    """Whether ``base_url`` points to Google's Gemini API (directly or via Cloudflare AI Gateway)."""
    parts = urlsplit(base_url)
    host = (parts.hostname or "").lower()
    if host == "googleapis.com" or host.endswith(".googleapis.com"):
        return True
    path = parts.path.rstrip("/").lower()
    return path == "/google-ai-studio" or "/google-ai-studio/" in f"{path}/"


def is_gemini_image_model(model: str, catalog_id: str | None = None) -> bool:
    """Whether ``model`` (or its catalog match) names a Gemini / Nano Banana native image model."""
    bare = model.strip().rsplit("/", 1)[-1].lower()
    if bare.startswith("gemini-") or "nano-banana" in bare:
        return True
    if catalog_id:
        cat = catalog_id.strip().lower()
        if cat.startswith("google/gemini-") or "nano-banana" in cat:
            return True
    return False


def resolve_api(base_url: str, explicit: Any = "auto") -> Api:
    """An explicit task override wins; otherwise recognize OpenRouter or Google by host."""
    if explicit not in ("auto", "openai", "openrouter", "google"):
        raise ValueError("api must be auto / openai / openrouter / google")
    if explicit != "auto":
        return explicit
    host = (urlsplit(base_url).hostname or "").lower()
    if "openrouter" in host:
        return "openrouter"
    if is_gemini_host(base_url):
        return "google"
    return "openai"


def resolve_image_api(
    base_url: str,
    model: str,
    explicit: Any = "auto",
    *,
    catalog_id: str | None = None,
) -> ImageApi:
    """Select OpenRouter, Gemini native, or OpenAI wire format for image generation."""
    if explicit not in ("auto", "openai", "openrouter", "gemini"):
        raise ValueError("api must be auto / openai / openrouter / gemini")
    if explicit != "auto":
        return explicit
    host = (urlsplit(base_url).hostname or "").lower()
    if "openrouter" in host:
        return "openrouter"
    if is_gemini_host(base_url) or is_gemini_image_model(model, catalog_id):
        return "gemini"
    return "openai"
