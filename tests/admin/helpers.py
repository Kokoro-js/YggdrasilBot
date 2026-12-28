"""The admin the API tests sign in as (``client`` in conftest.py sends it), and a provider made through the API."""

import httpx

ADMIN = "pytest-admin@example.invalid"


async def add_provider(client: httpx.AsyncClient, base_url: str, **fields: object) -> int:
    resp = await client.post("/api/providers", json={"name": "test", "base_url": base_url, **fields})
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]
