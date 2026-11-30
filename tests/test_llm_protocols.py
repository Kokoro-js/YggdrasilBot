"""Shared image/decision selection uses the host and honors explicit gateway protocols."""

import pytest

from yggdrasil.llm.protocols import resolve_api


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
