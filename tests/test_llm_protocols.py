"""Shared image/decision selection uses the host and honors explicit gateway protocols."""

import pytest

from yggdrasil.llm.protocols import gemini_root, resolve_api, resolve_image_api


@pytest.mark.parametrize(
    ("url", "explicit", "expected"),
    [
        ("https://openrouter.ai/api/v1", "auto", "openrouter"),
        ("https://gateway.example/v1", "openrouter", "openrouter"),
        ("https://openrouter-proxy.example/v1", "openai", "openai"),
        ("https://gateway.example/openrouter/v1", "auto", "openai"),
    ],
)
def test_protocol_selection(url, explicit, expected):
    assert resolve_api(url, explicit) == expected


def test_invalid_protocol_does_not_silently_select_an_api():
    with pytest.raises(ValueError, match="api must be"):
        resolve_api("https://gateway.example/v1", "typo")


@pytest.mark.parametrize(
    ("url", "model", "explicit", "catalog_id", "expected"),
    [
        # OpenRouter stays on OpenRouter even for Google Gemini image models.
        ("https://openrouter.ai/api/v1", "google/gemini-2.5-flash-image", "auto", None, "openrouter"),
        ("https://openrouter.ai/api/v1", "google/gemini-3.1-flash-image-preview", "auto", None, "openrouter"),
        # Google official hosts (native or OpenAI-compat URL) and Cloudflare AI Gateway resolve to Gemini.
        ("https://generativelanguage.googleapis.com", "gemini-2.5-flash-image", "auto", None, "gemini"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "models/gemini-2.5-flash-image",
            "auto",
            None,
            "gemini",
        ),
        (
            "https://gateway.ai.cloudflare.com/v1/acct/gw/google-ai-studio",
            "gemini-3-pro-image-preview",
            "auto",
            None,
            "gemini",
        ),
        # Relay gateways auto-detect Gemini / Nano Banana models by model name or catalog alias.
        ("https://relay.example/v1", "gemini-2.5-flash-image", "auto", None, "gemini"),
        ("https://relay.example/v1", "gemini-3.1-flash-image-preview", "auto", None, "gemini"),
        ("https://relay.example/v1", "nano-banana", "auto", None, "gemini"),
        ("https://relay.example/v1", "google/nano-banana-pro", "auto", None, "gemini"),
        ("https://relay.example/v1", "custom-banana", "auto", "google/gemini-2.5-flash-image", "gemini"),
        # Non-Gemini models on generic gateways stay OpenAI.
        ("https://relay.example/v1", "gpt-image-2.6-flare", "auto", None, "openai"),
        # Explicit overrides always win.
        ("https://relay.example/v1", "nano-banana", "openai", None, "openai"),
        ("https://relay.example/v1", "my-image-model", "gemini", None, "gemini"),
        ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash-image", "openai", None, "openai"),
    ],
)
def test_image_protocol_selection(url, model, explicit, catalog_id, expected):
    assert resolve_image_api(url, model, explicit, catalog_id=catalog_id) == expected


def test_invalid_image_protocol_raises():
    with pytest.raises(ValueError, match="api must be auto / openai / openrouter / gemini"):
        resolve_image_api("https://gateway.example/v1", "gemini-2.5-flash-image", "typo")


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com"),
        ("https://generativelanguage.googleapis.com/", "https://generativelanguage.googleapis.com"),
        ("https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com"),
        ("https://generativelanguage.googleapis.com/v1beta/openai", "https://generativelanguage.googleapis.com"),
        ("https://relay.example/v1", "https://relay.example"),
        (
            "https://gateway.ai.cloudflare.com/v1/acct/gw/google-ai-studio",
            "https://gateway.ai.cloudflare.com/v1/acct/gw/google-ai-studio",
        ),
    ],
)
def test_gemini_root_strips_version_and_openai_suffixes(base_url, expected):
    assert gemini_root(base_url) == expected
