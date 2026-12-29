import uuid
from collections.abc import Callable

import httpx
import pytest
from sqlalchemy import select

from tests.admin.helpers import add_provider
from tests.support.groups import fresh_group
from tests.support.routes import Routes
from yggdrasil.app.admin import providers as providers_api
from yggdrasil.core.db.models import CommandTrigger, ConfigAudit, Group, Provider, SettingsDoc, TaskRoute
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import GroupInfo, Snapshot
from yggdrasil.core.settings import Settings, effective_settings
from yggdrasil.llm.catalog import DEFAULT_TWINS, Catalog

VALID_TRIGGER = {"handler": "tldr", "match_type": "regex", "patterns": [r"总结最近(\d+)条"], "arg_template": "-n {0}"}


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"patterns": ["总结(最近"]}, "无法编译"),
        ({"allowed_roles": ["member", "moderator"]}, "未知角色"),
        ({"match_type": "fuzzy"}, "未知匹配方式"),
        ({"target": "everyone"}, "未知目标"),
        ({"handler": "rm_rf"}, "未知 handler"),
        ({"scope": "group"}, "group_id"),
        ({"scope": "global", "group_id": 123}, "group_id"),
        ({"patterns": ["  "]}, "至少需要一个 pattern"),
        ({"arg_template": "-n {user}"}, "参数模板"),
    ],
)
async def test_trigger_validation_rejects(
    client: httpx.AsyncClient, published: list[str], patch: dict, needle: str
) -> None:
    resp = await client.post("/api/triggers", json={**VALID_TRIGGER, **patch})
    assert resp.status_code == 422, resp.text
    assert needle in resp.text
    assert published == []


@pytest.mark.db
async def test_trigger_roundtrip_and_test_endpoint_unaffected_by_unknown_stored_handler(
    client: httpx.AsyncClient, published: list[str]
) -> None:
    resp = await client.post("/api/triggers", json={**VALID_TRIGGER, "allowed_roles": ["admin", "admin"]})
    assert resp.status_code == 200, resp.text
    rule = resp.json()
    assert rule["allowed_roles"] == ["admin"]
    assert published == [f"trigger.create {rule['id']}"]
    # Rows written by other tools (e.g. seeds with newer handlers) must still be listable.
    async with get_session() as s:
        row = await s.get(CommandTrigger, rule["id"])
        assert row is not None
        row.handler = "future.handler"
    listed = await client.get("/api/triggers")
    assert listed.status_code == 200
    assert [(t["id"], t["handler"]) for t in listed.json()] == [(rule["id"], "future.handler")]


@pytest.mark.db
@pytest.mark.parametrize(
    "doc",
    [
        {"interaction": {"forward_max_nodes": 0}},
        {"interaction": {"ack_delay": 1}},  # typo: would be silently ignored without the unknown-key check
        {"moderation": {"category_rules": {"Jailbreak": {"treshold": 0.3}}}},
        {"input_filter": {"patterns": ["ok", "(unclosed"]}},
        {"input_filter": {"patterns": ["foo|"]}},  # matches an empty line: would refuse every request
    ],
)
async def test_global_settings_put_rejects_invalid(client: httpx.AsyncClient, published: list[str], doc: dict) -> None:
    resp = await client.put("/api/settings/global", json=doc)
    assert resp.status_code == 422, resp.text
    assert published == []
    async with get_session() as s:
        assert await s.get(SettingsDoc, "global") is None


@pytest.mark.db
async def test_global_settings_roundtrip_is_sparse(client: httpx.AsyncClient, published: list[str]) -> None:
    resp = await client.put("/api/settings/global", json={"interaction": {"forward_max_nodes": 8}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["value"] == {"interaction": {"forward_max_nodes": 8}}
    assert body["effective"]["interaction"]["forward_max_nodes"] == 8
    # Untouched keys keep their defaults rather than being frozen into the document.
    assert body["effective"]["interaction"]["node_max_chars"] == body["defaults"]["interaction"]["node_max_chars"]
    assert published == ["settings.update global"]
    got = (await client.get("/api/settings/global")).json()
    assert got["value"] == {"interaction": {"forward_max_nodes": 8}}


@pytest.mark.db
async def test_group_settings_validated_over_global(client: httpx.AsyncClient) -> None:
    gid = fresh_group()
    assert (await client.put(f"/api/groups/{gid}", json={"name": "t", "enabled": False})).status_code == 200
    bad = await client.put(f"/api/settings/groups/{gid}", json={"ratelimit": {"user_per_minute": "many"}})
    assert bad.status_code == 422
    bad_upsert = await client.put(
        f"/api/groups/{gid}", json={"name": "t", "enabled": True, "settings": {"context": {"recent_messages": 999}}}
    )
    assert bad_upsert.status_code == 422
    ok = await client.put(f"/api/settings/groups/{gid}", json={"persona": {"name": "小树"}})
    assert ok.status_code == 200
    assert ok.json()["effective"]["persona"]["name"] == "小树"
    async with get_session() as s:
        g = await s.get(Group, gid)
        assert g is not None
        assert g.enabled is False
        assert g.settings == {"persona": {"name": "小树"}}


@pytest.mark.db
async def test_global_settings_put_rejects_group_override_conflict(
    client: httpx.AsyncClient, published: list[str]
) -> None:
    gid = fresh_group()
    assert (
        await client.put(
            f"/api/groups/{gid}",
            json={"name": "冲突测试群", "enabled": True, "settings": {"tools": {"sandbox_idle_min": 15}}},
        )
    ).status_code == 200
    published.clear()
    # 1200s = 20 min exceeds the group's 15-min idle timeout (cross-field validator fails on merged settings).
    resp = await client.put("/api/settings/global", json={"tools": {"sandbox_invocation_s": 1200}})
    assert resp.status_code == 422, resp.text
    assert str(gid) in resp.text
    assert published == []
    async with get_session() as s:
        assert await s.get(SettingsDoc, "global") is None


def test_snapshot_settings_falls_back_when_group_override_conflicts() -> None:
    snap = Snapshot(
        global_settings_doc={"tools": {"sandbox_invocation_s": 1200}},
        groups={10001: GroupInfo(10001, "g", True, {"tools": {"sandbox_idle_min": 15}})},
    )
    # Invalid merged group override degrades to global instead of crashing dispatch/worker.
    resolved = snap.settings(10001)
    assert resolved.tools.sandbox_invocation_s == 1200
    assert resolved.tools.sandbox_idle_min == snap.settings(None).tools.sandbox_idle_min


def test_effective_settings_replaces_map_fields_without_resurrecting_defaults() -> None:
    defaults = Settings()
    assert defaults.moderation.category_rules  # default category rules exist

    # Deleting all default moderation category rules persists instead of being merged back from defaults.
    cleared = effective_settings({"moderation": {"category_rules": {}}}, None)
    assert cleared.moderation.category_rules == {}
    # Sibling BaseModel fields in moderation still inherit defaults.
    assert cleared.moderation.enabled == defaults.moderation.enabled

    # Partial nested BaseModel overrides still merge field-by-field.
    toggled = effective_settings({"moderation": {"enabled": False}}, None)
    assert toggled.moderation.enabled is False
    assert toggled.moderation.category_rules == defaults.moderation.category_rules


@pytest.mark.db
async def test_search_provider_key_rules_and_default_endpoint(client: httpx.AsyncClient) -> None:
    secret = f"exa-{uuid.uuid4().hex}"
    keyless = await client.post("/api/search-providers", json={"name": "test", "kind": "exa"})
    assert keyless.status_code == 422
    no_url = await client.post("/api/search-providers", json={"name": "test", "kind": "searxng"})
    assert no_url.status_code == 422

    resp = await client.post(
        "/api/search-providers", json={"name": "test", "kind": "exa", "api_key": secret, "monthly_limit": 1300}
    )
    assert resp.status_code == 200, resp.text
    sid = resp.json()["id"]
    assert secret not in resp.text
    assert resp.json()["base_url"] == "https://api.exa.ai"
    assert resp.json()["api_key_masked"] == f"…{secret[-4:]}"
    # Clearing the only key of an Exa provider is refused; the stored key survives.
    cleared = await client.put(
        f"/api/search-providers/{sid}", json={"name": "test", "kind": "exa", "clear_api_key": True}
    )
    assert cleared.status_code == 422
    listed = await client.get("/api/search-providers")
    [row] = listed.json()
    assert row["api_key_masked"] == f"…{secret[-4:]}"
    assert row["monthly_limit"] == 1300
    assert secret not in listed.text
    # The key does not follow the source to another host, unless it is given again.
    moved = {"name": "test", "kind": "exa", "base_url": "https://evil.example.net"}
    assert (await client.put(f"/api/search-providers/{sid}", json=moved)).status_code == 422
    assert (await client.put(f"/api/search-providers/{sid}", json={**moved, "api_key": secret})).status_code == 200


_CATALOG = Catalog(
    {
        "anthropic": {"models": {"claude-x": {"modalities": {"input": ["text", "image"]}, "tool_call": True}}},
        "acme": {"models": {"text-only": {"modalities": {"input": ["text"]}, "tool_call": False}}},
    }
)


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """models.dev lists ``_CATALOG``."""

    async def _load() -> Catalog:
        return _CATALOG

    monkeypatch.setattr(providers_api, "load_catalog", _load)


@pytest.mark.db
@pytest.mark.usefixtures("catalog")
async def test_aliases_resolve_caps_and_routes_reject_incapable_models(client: httpx.AsyncClient) -> None:
    pid = await add_provider(client, "http://127.0.0.1:9/v1")
    async with get_session() as s:
        row = await s.get(Provider, pid)
        assert row is not None
        row.models = ["gw/claude-x", "gw/text-only", "house-model"]
    res = await client.put(
        f"/api/providers/{pid}/aliases", json={"aliases": {"house-model": "anthropic/claude-x", "ghost": "no/such"}}
    )
    assert res.status_code == 200, res.text
    body = res.json()
    caps = body["provider"]["model_caps"]
    assert set(caps) == {"gw/claude-x", "gw/text-only", "house-model"}
    assert caps["house-model"]["vision"] is True
    assert body["unmatched"] == ["ghost"]

    bad = await client.put("/api/routes/vision", json={"provider_id": pid, "model": "gw/text-only"})
    assert bad.status_code == 422
    assert "不支持看图" in bad.text
    bad_fb = await client.put(
        "/api/routes/chat",
        json={
            "provider_id": pid,
            "model": "gw/claude-x",
            "fallback_provider_id": pid,
            "fallback_model": "gw/text-only",
        },
    )
    assert bad_fb.status_code == 422
    assert "不支持工具调用" in bad_fb.text
    async with get_session() as s:
        assert await s.get(TaskRoute, "vision") is None


@pytest.mark.db
@pytest.mark.usefixtures("catalog")
async def test_twins_and_manual_caps_fill_in_what_the_catalog_leaves_out(client: httpx.AsyncClient) -> None:
    pid = await add_provider(client, "http://127.0.0.1:9/v1")

    async def caps_of(model: str) -> dict | None:
        [provider] = (await client.get("/api/providers")).json()
        return provider["model_caps"].get(model)

    async with get_session() as s:
        row = await s.get(Provider, pid)
        assert row is not None
        row.models = ["gw/claude-y", "gw/text-only"]
    built_in = (await client.get("/api/model-catalog/twins")).json()["twins"]
    assert built_in == [{"model": name, "same_as": twin} for name, twin in DEFAULT_TWINS]

    repeated = await client.put(
        "/api/model-catalog/twins",
        json={"twins": [{"model": "claude-y", "same_as": "claude-x"}, {"model": " Claude-Y ", "same_as": "text-only"}]},
    )
    assert repeated.status_code == 422
    assert "claude-y" in repeated.text

    saved = await client.put("/api/model-catalog/twins", json={"twins": [{"model": "Claude-Y", "same_as": "claude-x"}]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["twins"] == [{"model": "claude-y", "same_as": "claude-x"}]
    # Saving the list recomputed the provider that was already there, without a refresh of its models.
    twin = await caps_of("gw/claude-y")
    assert twin is not None
    assert (twin["catalog_id"], twin["vision"]) == ("anthropic/claude-y", True)

    typed = {
        "vision": False,
        "pdf": False,
        "tools": True,
        "reasoning": False,
        "context": 32000,
        "output": None,
        "image_output": False,
    }
    res = await client.put(f"/api/providers/{pid}/manual-caps", json={"model": "gw/claude-y", "caps": typed})
    assert res.status_code == 200, res.text
    assert res.json()["provider"]["model_caps"]["gw/claude-y"] == {"catalog_id": "manual:gw/claude-y", **typed}
    # Neither an alias saved afterwards nor a new twin list takes it back.
    await client.put(f"/api/providers/{pid}/aliases", json={"aliases": {"gw/claude-y": "anthropic/claude-x"}})
    await client.put("/api/model-catalog/twins", json={"twins": []})
    assert await caps_of("gw/claude-y") == {"catalog_id": "manual:gw/claude-y", **typed}
    blind = await client.put("/api/routes/vision", json={"provider_id": pid, "model": "gw/claude-y"})
    assert blind.status_code == 422
    assert "手动填写" in blind.text

    back = await client.put(f"/api/providers/{pid}/manual-caps", json={"model": "gw/claude-y", "caps": None})
    assert back.json()["provider"]["manual_caps"] == {}
    assert back.json()["provider"]["model_caps"]["gw/claude-y"]["catalog_id"] == "anthropic/claude-x"


def _arch_model(mid: str, inputs: list[str], outputs: list[str], params: list[str], **extra: object) -> dict:
    return {
        "id": mid,
        "architecture": {"input_modalities": inputs, "output_modalities": outputs},
        "supported_parameters": params,
        **extra,
    }


_OR_TEXT = [
    _arch_model(
        "openai/gpt-x",
        ["text", "image", "file"],
        ["text"],
        ["tools", "include_reasoning"],
        context_length=400000,
        top_provider={"max_completion_tokens": 128000},
    ),
    _arch_model("acme/plain", ["text"], ["text"], ["temperature"], context_length=None, top_provider=None),
    _arch_model("google/gemini-img", ["text", "image"], ["text", "image"], ["tools"]),
]
_OR_IMAGE = [
    _arch_model("google/gemini-img", ["text", "image"], ["text", "image"], ["tools"]),
    _arch_model("openai/gpt-image-z", ["text", "image"], ["image"], []),
]


def _upstream(monkeypatch: pytest.MonkeyPatch, host: str, answer: Callable[[httpx.Request], dict]) -> Routes:
    """``host`` answers every request with ``answer``'s JSON."""
    routes = Routes({host: lambda r: httpx.Response(200, json=answer(r))})
    routes.install(monkeypatch)
    return routes


@pytest.mark.db
@pytest.mark.usefixtures("catalog")
async def test_refresh_merges_openrouter_image_models_with_upstream_caps(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = _upstream(
        monkeypatch,
        "router.example.com",
        lambda r: {"data": _OR_IMAGE if r.url.params.get("output_modalities") == "image" else _OR_TEXT},
    )
    pid = await add_provider(client, "https://router.example.com/api/v1", api_key="sk-test")
    aliased = await client.put(f"/api/providers/{pid}/aliases", json={"aliases": {"acme/plain": "anthropic/claude-x"}})
    assert aliased.status_code == 200, aliased.text

    res = await client.post(f"/api/providers/{pid}/refresh-models")
    assert res.status_code == 200, res.text
    body = res.json()
    assert [(r.url.path, r.url.params.get("output_modalities")) for r in upstream.seen] == [
        ("/api/v1/models", None),
        ("/api/v1/models", "image"),
    ]
    assert all(r.headers["authorization"] == "Bearer sk-test" for r in upstream.seen)
    assert body["probe"]["model_count"] == 4
    provider = body["provider"]
    assert provider["models"] == ["acme/plain", "google/gemini-img", "openai/gpt-image-z", "openai/gpt-x"]
    caps = provider["model_caps"]
    assert caps["openai/gpt-x"] == {
        "catalog_id": "upstream:openai/gpt-x",
        "vision": True,
        "pdf": True,
        "tools": True,
        "reasoning": True,
        "context": 400000,
        "output": 128000,
        "image_output": False,
    }
    assert caps["openai/gpt-image-z"]["image_output"] is True
    assert caps["openai/gpt-image-z"]["tools"] is False
    assert caps["google/gemini-img"]["image_output"] is True
    # The alias still wins over what the provider reports.
    assert caps["acme/plain"]["catalog_id"] == "anthropic/claude-x"

    # Dropping the alias falls back to the stored upstream caps, not to "unknown".
    unaliased = await client.put(f"/api/providers/{pid}/aliases", json={"aliases": {}})
    plain = unaliased.json()["provider"]["model_caps"]["acme/plain"]
    assert (plain["catalog_id"], plain["tools"], plain["context"]) == ("upstream:acme/plain", False, None)

    no_image = await client.put("/api/routes/image", json={"provider_id": pid, "model": "openai/gpt-x"})
    assert no_image.status_code == 422
    assert "出图" in no_image.text
    assert "上游 /models" in no_image.text
    image_only_chat = await client.put("/api/routes/chat", json={"provider_id": pid, "model": "openai/gpt-image-z"})
    assert image_only_chat.status_code == 422
    assert "工具调用" in image_only_chat.text
    ok = await client.put("/api/routes/image", json={"provider_id": pid, "model": "openai/gpt-image-z"})
    assert ok.status_code == 200, ok.text


@pytest.mark.db
@pytest.mark.usefixtures("catalog")
async def test_refresh_plain_openai_upstream_single_call_without_upstream_caps(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "local" is how llama.cpp lists a model: modalities without supported_parameters, which says nothing on tools.
    modalities = {"input_modalities": ["text"], "output_modalities": ["text"]}
    models = [{"id": "gw/claude-x"}, {"id": "local", "architecture": modalities}]
    upstream = _upstream(monkeypatch, "gw.example.com", lambda _r: {"object": "list", "data": models})
    pid = await add_provider(client, "https://gw.example.com/v1")
    async with get_session() as s:
        row = await s.get(Provider, pid)
        assert row is not None
        row.upstream_caps = {
            "gone": {"catalog_id": "upstream:gone", "vision": True, "pdf": False, "tools": True, "reasoning": False}
        }
    res = await client.post(f"/api/providers/{pid}/refresh-models")
    assert res.status_code == 200, res.text
    assert len(upstream.seen) == 1
    provider = res.json()["provider"]
    assert provider["models"] == ["gw/claude-x", "local"]
    assert {k: v["catalog_id"] for k, v in provider["model_caps"].items()} == {"gw/claude-x": "anthropic/claude-x"}
    routed = await client.put("/api/routes/tldr", json={"provider_id": pid, "model": "local"})
    assert routed.status_code == 200, routed.text
    async with get_session() as s:
        row = await s.get(Provider, pid)
        assert row is not None
        assert row.upstream_caps == {}


@pytest.mark.db
@pytest.mark.parametrize(("key", "changed"), [("api_key", "key_changed"), ("balance_key", "balance_key_changed")])
async def test_a_provider_key_is_write_only_clearable_and_does_not_follow_a_new_host(
    client: httpx.AsyncClient, key: str, changed: str
) -> None:
    secret = f"sk-{uuid.uuid4().hex}"
    body = {"name": "pytest", "base_url": "https://good.example.com/v1/", "api_format": "anthropic"}
    made = await client.post("/api/providers", json={**body, key: secret})
    assert made.status_code == 200, made.text
    assert (made.json()["base_url"], made.json()["api_format"]) == ("https://good.example.com/v1", "anthropic")
    url = f"/api/providers/{made.json()['id']}"

    # Saved without a key, on another path of the same host: the stored one stays.
    kept = await client.put(url, json={**body, "base_url": "https://good.example.com/v2"})
    assert [r.json()[f"{key}_masked"] for r in (made, kept)] == [f"…{secret[-4:]}"] * 2
    other = {**body, "base_url": "https://other.example.net/v1"}
    assert (await client.put(url, json=other)).status_code == 422  # the stored key would go to the new host
    listed = await client.get("/api/providers")
    async with get_session() as s:
        stored = await s.scalar(select(getattr(Provider, f"{key}_enc")))
    assert stored is not None
    assert secret.encode() not in stored

    cleared = await client.put(url, json={**other, f"clear_{key}": True})
    assert (cleared.status_code, cleared.json()[f"{key}_masked"]) == (200, None)
    async with get_session() as s:
        details = (await s.scalars(select(ConfigAudit.detail).order_by(ConfigAudit.id))).all()
    assert [d[changed] for d in details[1:]] == [False, True]
    assert all(secret not in text for text in (made.text, kept.text, listed.text, str(details)))
