"""Schema and validation checks for sticker vision tagging (no DB required)."""

from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer

from yggdrasil.domain.stickers.tagging import StickerTags

_BASE: dict[str, Any] = {
    "description": "猫猫歪头",
    "emotions": ["困惑"],
    "usage": "看不懂时",
    "safe": True,
}


def _collect_enums(node: Any) -> list[list[Any]]:
    enums: list[list[Any]] = []
    if isinstance(node, dict):
        if isinstance(node.get("enum"), list):
            enums.append(node["enum"])
        for value in node.values():
            enums.extend(_collect_enums(value))
    elif isinstance(node, list):
        for item in node:
            enums.extend(_collect_enums(item))
    return enums


def test_sticker_tags_schema_has_no_empty_enum_values_for_gemini() -> None:
    """Gemini rejects empty strings inside function-declaration parameter enums."""
    for schema in (
        StickerTags.model_json_schema(),
        GoogleJsonSchemaTransformer(StickerTags.model_json_schema()).walk(),
    ):
        enums = _collect_enums(schema)
        assert enums
        assert all(val != "" for enum in enums for val in enum)


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_sticker_tags_accepts_null_and_empty_unsafe_category(raw: str | None) -> None:
    tags = StickerTags.model_validate(_BASE | {"unsafe_category": raw})
    assert tags.unsafe_category is None


def test_sticker_tags_accepts_omitted_and_valid_unsafe_category() -> None:
    assert StickerTags.model_validate(_BASE).unsafe_category is None
    flagged = StickerTags.model_validate(_BASE | {"safe": False, "unsafe_category": "gore"})
    assert flagged.unsafe_category == "gore"


def test_sticker_tags_rejects_unknown_unsafe_category() -> None:
    with pytest.raises(ValidationError):
        StickerTags.model_validate(_BASE | {"safe": False, "unsafe_category": "spam"})
