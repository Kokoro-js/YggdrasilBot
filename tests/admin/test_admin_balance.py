import httpx
import pytest

from tests.admin.helpers import add_provider
from tests.support.routes import Routes

pytestmark = pytest.mark.db


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Routes:
    """Every outbound HTTP call (the admin test client itself goes through ASGI)."""
    routes = Routes()
    routes.install(monkeypatch)
    return routes


def _auth(upstream: Routes, url: str) -> list[str]:
    return [r.headers["authorization"] for r in upstream.seen if str(r.url) == url]


async def test_deepseek_balance_parses_string_amounts_per_currency(client: httpx.AsyncClient, upstream: Routes) -> None:
    upstream.answers["https://api.deepseek.com/user/balance"] = httpx.Response(
        200,
        json={
            "is_available": True,
            # As DeepSeek answers for a CNY account: the empty USD entry comes first.
            "balance_infos": [
                {"currency": "USD", "total_balance": "0.00", "granted_balance": "0.00", "topped_up_balance": "0.00"},
                {
                    "currency": "CNY",
                    "total_balance": "110.00",
                    "granted_balance": "10.00",
                    "topped_up_balance": "100.00",
                },
            ],
        },
    )
    pid = await add_provider(client, "https://api.deepseek.com/v1", api_key="sk-deepseek")

    resp = await client.get(f"/api/providers/{pid}/balance")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["kind"], body["available"]) == ("deepseek", True)
    # The currency holding money leads (the console shows the first amount), then the rest.
    assert [(a["label"], a["currency"], a["value"]) for a in body["amounts"]] == [
        ("余额", "CNY", 110.0),
        ("赠送", "CNY", 10.0),
        ("充值", "CNY", 100.0),
        ("余额", "USD", 0.0),
        ("赠送", "USD", 0.0),
        ("充值", "USD", 0.0),
    ]
    assert _auth(upstream, "https://api.deepseek.com/user/balance") == ["Bearer sk-deepseek"]


async def test_openrouter_uses_credits_with_balance_key_else_key_usage(
    client: httpx.AsyncClient, upstream: Routes
) -> None:
    base = "https://openrouter.ai/api/v1"
    upstream.answers[f"{base}/credits"] = lambda r: (
        httpx.Response(200, json={"data": {"total_credits": 100.5, "total_usage": 25.75}})
        if r.headers["authorization"] == "Bearer mgmt-key"
        else httpx.Response(403, json={"error": {"message": "forbidden"}})
    )
    upstream.answers[f"{base}/key"] = httpx.Response(
        200, json={"data": {"label": "bot", "limit": 20, "limit_remaining": 12.5, "usage": 7.5}}
    )
    pid = await add_provider(client, base, api_key="sk-or-normal", balance_key="mgmt-key")

    with_mgmt = (await client.get(f"/api/providers/{pid}/balance")).json()
    assert [(a["label"], a["currency"], a["value"]) for a in with_mgmt["amounts"]] == [
        ("余额", "USD", 74.75),
        ("已用", "USD", 25.75),
        ("总充值", "USD", 100.5),
    ]
    assert with_mgmt["available"] is True
    assert _auth(upstream, f"{base}/key") == []

    body = {"name": "test", "base_url": base, "clear_balance_key": True}
    cleared = await client.put(f"/api/providers/{pid}", json=body)
    assert cleared.status_code == 200
    without = (await client.get(f"/api/providers/{pid}/balance")).json()
    assert [(a["label"], a["value"]) for a in without["amounts"]] == [
        ("key 剩余", 12.5),
        ("key 限额", 20.0),
        ("key 已用", 7.5),
    ]
    assert without["note"]
    assert _auth(upstream, f"{base}/key") == ["Bearer sk-or-normal"]


async def test_openrouter_bad_management_key_is_an_upstream_error(client: httpx.AsyncClient, upstream: Routes) -> None:
    base = "https://openrouter.ai/api/v1"
    upstream.answers[f"{base}/credits"] = httpx.Response(403, json={"error": {"message": "forbidden"}})
    pid = await add_provider(client, base, api_key="sk-or-normal", balance_key="not-management")

    resp = await client.get(f"/api/providers/{pid}/balance")

    assert resp.status_code == 503
    assert "403" in resp.json()["detail"]
    assert "not-management" not in resp.text


@pytest.mark.parametrize(
    ("hard_limit", "cents", "remaining", "note"),
    [(74.75, 2525, 49.5, "网关额度，单位随站点的额度显示设置"), (100000000.0, 1234, None, "不限额度")],
)
async def test_newapi_remaining_from_subscription_and_usage_cents(
    client: httpx.AsyncClient,
    upstream: Routes,
    hard_limit: float,
    cents: int,
    remaining: float | None,
    note: str,
) -> None:
    base = "https://gateway.example.com/v1"
    upstream.answers[f"{base}/dashboard/billing/subscription"] = httpx.Response(
        200, json={"object": "billing_subscription", "hard_limit_usd": hard_limit, "soft_limit_usd": hard_limit}
    )
    upstream.answers[f"{base}/dashboard/billing/usage"] = httpx.Response(
        200, json={"object": "list", "total_usage": cents}
    )
    pid = await add_provider(client, base, api_key="sk-gateway")

    body = (await client.get(f"/api/providers/{pid}/balance")).json()

    assert body["kind"] == "new-api"
    assert [(a["label"], a["currency"], a["value"]) for a in body["amounts"]] == [
        ("剩余额度", None, remaining),
        ("已用", None, cents / 100),
    ]
    assert body["note"] == note
    assert body["available"] is True


async def test_server_without_billing_api_is_unsupported(client: httpx.AsyncClient, upstream: Routes) -> None:
    pid = await add_provider(client, "https://llm.example.com/v1", api_key="sk-local")

    resp = await client.get(f"/api/providers/{pid}/balance")

    assert resp.status_code == 422
    assert "不支持余额查询" in resp.json()["detail"]
    assert (await client.get("/api/providers/2147483000/balance")).status_code == 404


async def test_search_provider_balance_not_for_web_only_kinds(client: httpx.AsyncClient, upstream: Routes) -> None:
    upstream.answers["https://api.deepseek.com/user/balance"] = httpx.Response(
        200, json={"is_available": False, "balance_infos": []}
    )
    ids: dict[str, int] = {}
    for kind, extra in (
        ("deepseek", {"api_key": "sk-search", "base_url": "https://search-proxy.example.com"}),
        ("exa", {"api_key": "exa-key"}),
    ):
        resp = await client.post("/api/search-providers", json={"name": kind, "kind": kind, **extra})
        assert resp.status_code == 200, resp.text
        ids[kind] = resp.json()["id"]

    deepseek = await client.get(f"/api/search-providers/{ids['deepseek']}/balance")
    assert deepseek.status_code == 200, deepseek.text
    assert deepseek.json()["available"] is False
    assert _auth(upstream, "https://api.deepseek.com/user/balance") == ["Bearer sk-search"]

    exa = await client.get(f"/api/search-providers/{ids['exa']}/balance")
    assert exa.status_code == 422
    assert (await client.get("/api/search-providers/2147483000/balance")).status_code == 404


async def test_x_balance_shows_total_with_prepaid_free_and_grant_expiry(
    client: httpx.AsyncClient, upstream: Routes
) -> None:
    upstream.answers["https://api.x.com/2/usage/credits"] = httpx.Response(
        200,
        json={
            "data": {
                "free_balance": 19.74,
                "free_grants": [
                    {"amount": 4.74, "expires_at": "2027-02-01T00:00:00.000Z"},
                    {"amount": 15.0, "expires_at": "2027-01-26T19:02:23.000Z"},
                ],
                # prepaid may go negative; total is clamped at 0 upstream.
                "prepaid_balance": -20.0,
                "total_balance": 0.0,
            }
        },
    )
    resp = await client.post("/api/search-providers", json={"name": "x", "kind": "x", "api_key": "x-bearer"})
    assert resp.status_code == 200, resp.text

    body = (await client.get(f"/api/search-providers/{resp.json()['id']}/balance")).json()

    assert (body["kind"], body["available"]) == ("x", False)
    assert [(a["label"], a["value"]) for a in body["amounts"]] == [("余额", 0.0), ("充值", -20.0), ("赠送", 19.74)]
    assert body["note"] == "赠送 $15.00 于 2027-01-26 到期；赠送 $4.74 于 2027-02-01 到期"
    assert _auth(upstream, "https://api.x.com/2/usage/credits") == ["Bearer x-bearer"]
