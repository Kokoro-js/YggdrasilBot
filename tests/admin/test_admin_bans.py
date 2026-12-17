"""The bans page's API against the local database: banning for a time, the list of bans in force, lifting one, and
the runtime config the bot reads them from."""

from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import delete

from tests.admin.helpers import ADMIN
from tests.support.groups import fresh_group
from yggdrasil import runtime
from yggdrasil.db.models import Ban, ConfigAudit
from yggdrasil.db.session import get_session

pytestmark = pytest.mark.db

GROUP, MEMBER, OTHER, OWNER = fresh_group(), 22001, 22002, 22003


@pytest.fixture(autouse=True)
async def _rows(snapshot: Callable[..., runtime.Snapshot]) -> AsyncIterator[None]:
    snapshot(groups={GROUP: runtime.GroupInfo(GROUP, "g", True, {})}, superusers=frozenset({OWNER}))
    yield
    async with get_session() as s:
        await s.execute(delete(Ban).where(Ban.user_id.in_((MEMBER, OTHER, OWNER))))
        await s.execute(delete(ConfigAudit).where(ConfigAudit.actor == ADMIN))


async def _mine(client: httpx.AsyncClient) -> list[dict[str, object]]:
    return [ban for ban in (await client.get("/api/bans")).json() if ban["user_id"] in (MEMBER, OTHER)]


async def test_a_ban_lasts_its_minutes_and_a_new_one_in_the_same_scope_replaces_it(
    client: httpx.AsyncClient, published: list[str]
) -> None:
    day = await client.post("/api/bans", json={"user_id": MEMBER, "minutes": 1440, "reason": " 刷屏 "})
    in_group = await client.post("/api/bans", json={"user_id": MEMBER, "group_id": GROUP, "minutes": 10})
    hour = await client.post("/api/bans", json={"user_id": MEMBER, "minutes": 60})

    assert (day.status_code, in_group.status_code, hour.status_code) == (200, 200, 200)
    assert (day.json()["reason"], day.json()["created_by"]) == ("刷屏", ADMIN)
    bans = await _mine(client)
    assert [(ban["group_id"], ban["id"]) for ban in bans] == [(None, hour.json()["id"]), (GROUP, in_group.json()["id"])]
    left = datetime.fromisoformat(str(bans[0]["until"])) - datetime.now(UTC)
    assert timedelta(minutes=59) < left <= timedelta(minutes=60)
    assert published == [f"ban.create {MEMBER}"] * 3  # every process reloads its bans


async def test_who_and_where_cannot_be_banned(client: httpx.AsyncClient) -> None:
    owner = await client.post("/api/bans", json={"user_id": OWNER, "minutes": 5})
    nowhere = await client.post("/api/bans", json={"user_id": MEMBER, "group_id": GROUP + 500_000, "minutes": 5})
    forever = await client.post("/api/bans", json={"user_id": MEMBER, "minutes": 0})

    assert (owner.status_code, nowhere.status_code, forever.status_code) == (409, 404, 422)
    assert await _mine(client) == []


async def test_the_bot_reads_bans_in_force_and_stops_at_a_lifted_one(
    client: httpx.AsyncClient, snapshot: Callable[..., runtime.Snapshot]
) -> None:
    ban = (await client.post("/api/bans", json={"user_id": MEMBER, "group_id": GROUP, "minutes": 5})).json()
    async with get_session() as s:  # one that ran out a minute ago
        s.add(Ban(user_id=OTHER, group_id=None, until=datetime.now(UTC) - timedelta(minutes=1), created_by=ADMIN))

    loaded = await runtime.load()
    snapshot()  # back to the config this test signs in under
    assert loaded.banned(MEMBER, GROUP)
    assert not loaded.banned(MEMBER, None)  # banned in the group only
    assert not loaded.banned(OTHER, GROUP)
    assert [b["user_id"] for b in await _mine(client)] == [MEMBER]  # the list leaves out what ran out

    assert (await client.delete(f"/api/bans/{ban['id']}")).status_code == 200
    assert (await client.delete(f"/api/bans/{ban['id']}")).status_code == 404
    assert not (await runtime.load()).banned(MEMBER, GROUP)
