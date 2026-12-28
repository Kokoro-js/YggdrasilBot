from yggdrasil.llm.catalog import Catalog

_TEXT = {"modalities": {"input": ["text"]}, "tool_call": True, "limit": {"context": 8000}}
_SEEING = {"modalities": {"input": ["text", "image", "pdf"]}, "tool_call": True, "limit": {"context": 1_000_000}}

CATALOG = Catalog(
    {
        # Aggregator listed first with wrong data: the vendor's own entry must still win.
        "openrouter": {"models": {"claude-x": _TEXT, "anthropic/claude-x": _TEXT}},
        "anthropic": {"models": {"claude-x": _SEEING}},
        "deepseek": {"models": {"deepseek-chat": _TEXT}},
    }
)


def test_gateway_prefixes_are_stripped_and_vendor_entry_preferred() -> None:
    caps = CATALOG.lookup("cvp/claude-x")
    assert caps is not None
    assert (caps.catalog_id, caps.vision, caps.pdf, caps.context) == ("anthropic/claude-x", True, True, 1_000_000)


def test_exact_provider_model_key_wins_over_bare_match() -> None:
    caps = CATALOG.lookup("openrouter/claude-x")
    assert caps is not None
    assert caps.catalog_id == "openrouter/claude-x"
    assert caps.vision is False


def test_alias_overrides_and_unmatched_ids_are_left_out() -> None:
    out = CATALOG.resolve(["my-model", "cvp/claude-x", "unknown"], {"my-model": "deepseek/deepseek-chat"})
    assert set(out) == {"my-model", "cvp/claude-x"}
    assert out["my-model"]["catalog_id"] == "deepseek/deepseek-chat"
    assert out["my-model"]["vision"] is False


def test_alias_that_does_not_resolve_does_not_fall_back_to_the_id() -> None:
    assert CATALOG.resolve(["cvp/claude-x"], {"cvp/claude-x": "nope/missing"}) == {}


def test_mythos_has_the_capabilities_of_the_fable_of_its_version_under_its_own_name() -> None:
    # models.dev lists what anyone can call; Mythos is Fable for verified organizations.
    catalog = Catalog({"anthropic": {"models": {"claude-fable-5-2": _SEEING, "claude-opus-5": _TEXT}}})
    for model_id in ("cvp/claude-mythos-5-2", "anthropic/claude-mythos-5-2"):  # as listed, and as an alias names it
        caps = catalog.lookup(model_id)
        assert caps is not None
        assert (caps.catalog_id, caps.vision, caps.context) == ("anthropic/claude-mythos-5-2", True, 1_000_000)
    assert catalog.lookup("cvp/claude-mythos-9") is None  # no Fable of that version to go by

    listed = Catalog({"anthropic": {"models": {"claude-fable-5-2": _SEEING, "claude-mythos-5-2": _TEXT}}})
    caps = listed.lookup("cvp/claude-mythos-5-2")
    assert caps is not None
    assert caps.vision is False  # its own entry wins once the catalog has one


def test_a_saved_twin_list_stands_in_for_the_built_in_one() -> None:
    catalog = Catalog({"anthropic": {"models": {"claude-opus-5-5": _SEEING, "claude-fable-5-2": _SEEING}}})
    twins = [("claude-opus-5-6", "claude-opus-5-5")]
    caps = catalog.lookup("cvp/claude-opus-5-6", twins)
    assert caps is not None
    assert (caps.catalog_id, caps.context) == ("anthropic/claude-opus-5-6", 1_000_000)
    assert catalog.resolve(["cvp/claude-opus-5-6"], {}, twins=twins)["cvp/claude-opus-5-6"]["vision"] is True
    assert catalog.lookup("cvp/claude-opus-5-6") is None  # the built-in list doesn't know it
    assert catalog.lookup("cvp/claude-mythos-5-2", twins) is None  # and the saved list is the whole list
