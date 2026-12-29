"""Unified proxy configuration and routing for read_url / web_search / read_x / search_x."""

import httpcore
import httpx
import pytest
from pydantic import ValidationError

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.errors import ToolError
from yggdrasil.core.settings import Settings
from yggdrasil.tools import net, ssrf


def test_settings_validates_web_proxy_scheme() -> None:
    assert Settings.model_validate({"tools": {"web_proxy": ""}}).tools.web_proxy == ""
    assert (
        Settings.model_validate({"tools": {"web_proxy": "  http://127.0.0.1:7890  "}}).tools.web_proxy
        == "http://127.0.0.1:7890"
    )
    assert (
        Settings.model_validate({"tools": {"web_proxy": "https://proxy.example:8443"}}).tools.web_proxy
        == "https://proxy.example:8443"
    )
    with pytest.raises(ValidationError, match="http:// 或 https://"):
        Settings.model_validate({"tools": {"web_proxy": "socks5://127.0.0.1:1080"}})
    with pytest.raises(ValidationError, match="http:// 或 https://"):
        Settings.model_validate({"tools": {"web_proxy": "127.0.0.1:7890"}})


def test_proxy_resolution_precedence_and_local_bypass(snapshot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(APP_CONFIG, "web_proxy", "http://env-proxy:7890")
    snapshot(global_settings_doc={})
    assert net.web_proxy() == "http://env-proxy:7890"
    assert net.proxy_for("https://generativelanguage.googleapis.com/v1beta/models") == "http://env-proxy:7890"
    assert net.proxy_for("http://searxng:8080/search") is None
    assert net.proxy_for("http://127.0.0.1:8080/search") is None
    assert net.proxy_for("http://192.168.1.5:8080/search") is None
    assert net.proxy_for("http://browser.yggdrasil.svc/render") is None

    # Dashboard setting overrides YGG_WEB_PROXY.
    snapshot(global_settings_doc={"tools": {"web_proxy": "http://ui-proxy:8080"}})
    assert net.web_proxy() == "http://ui-proxy:8080"
    assert net.proxy_for("https://api.x.ai/v1/responses") == "http://ui-proxy:8080"
    assert net.proxy_for("https://api.x.ai/v1/responses", proxy="http://override:9000") == "http://override:9000"


async def test_ssrf_check_url_with_proxy_still_blocks_private_targets_and_skips_local_dns(
    snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot(global_settings_doc={"tools": {"web_proxy": "http://127.0.0.1:7890"}})

    async def fail_dns(*_args, **_kwargs):
        raise AssertionError("local DNS should not run when outbound proxy is configured")

    monkeypatch.setattr(ssrf, "resolve_public", fail_dns)
    assert await ssrf.check_url("https://vertexaisearch.cloud.google.com/grounding-api-redirect/x") == (
        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/x"
    )
    for blocked in (
        "http://127.0.0.1/admin",
        "http://192.168.1.1/",
        "http://localhost:8080/",
        "http://searxng:8080/",
        "http://app.svc.cluster.local/",
        "file:///etc/passwd",
    ):
        with pytest.raises(ToolError):
            await ssrf.check_url(blocked)


async def test_guarded_client_uses_proxy_pool_and_still_vets_requests(snapshot) -> None:
    snapshot(global_settings_doc={"tools": {"web_proxy": "http://127.0.0.1:7890"}})
    async with ssrf.guarded_client() as client:
        transport = client._transport  # pyright: ignore[reportPrivateUsage]
        assert isinstance(transport, ssrf.GuardedTransport)
        assert isinstance(transport._pool, httpcore.AsyncHTTPProxy)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(ToolError):
            await client.get("http://127.0.0.1:9999/secret")


def test_outbound_client_configures_proxy_for_public_and_direct_for_local(snapshot) -> None:
    snapshot(global_settings_doc={"tools": {"web_proxy": "http://127.0.0.1:7890"}})
    pub = net.outbound_client(target_url="https://api.fxtwitter.com/2/thread/1")
    loc = net.outbound_client(target_url="http://searxng:8080/search")
    pub_transport = pub._transport_for_url(httpx.URL("https://api.fxtwitter.com/2/thread/1"))  # pyright: ignore[reportPrivateUsage]
    loc_transport = loc._transport_for_url(httpx.URL("http://searxng:8080/search"))  # pyright: ignore[reportPrivateUsage]
    assert isinstance(pub_transport._pool, httpcore.AsyncHTTPProxy)  # type: ignore[union-attr]  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    assert isinstance(loc_transport._pool, httpcore.AsyncConnectionPool)  # type: ignore[union-attr]  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    assert not isinstance(loc_transport._pool, httpcore.AsyncHTTPProxy)  # type: ignore[union-attr]  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]


async def test_shared_outbound_client_reuses_per_proxy_and_closes(snapshot) -> None:
    snapshot(global_settings_doc={"tools": {"web_proxy": "http://127.0.0.1:7890"}})
    try:
        pub1 = net.shared_outbound_client(target_url="https://api.exa.ai/search")
        pub2 = net.shared_outbound_client(target_url="https://api.deepseek.com/v1/tools/search")
        loc1 = net.shared_outbound_client(target_url="http://searxng:8080/search")
        loc2 = net.shared_outbound_client(target_url="http://127.0.0.1:8080/search")
        assert pub1 is pub2
        assert loc1 is loc2
        assert pub1 is not loc1

        # Changing the configured proxy returns a distinct pooled client immediately.
        snapshot(global_settings_doc={"tools": {"web_proxy": "http://127.0.0.1:7891"}})
        pub3 = net.shared_outbound_client(target_url="https://api.exa.ai/search")
        assert pub3 is not pub1
    finally:
        await net.close_shared_clients()
    assert pub1.is_closed
    assert loc1.is_closed
    assert pub3.is_closed
