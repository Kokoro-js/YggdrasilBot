"""The invocation log names who asked, by their latest group card; a running invocation can be stopped."""

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from sqlalchemy import update

from tests.support.groups import fresh_group
from yggdrasil.db.models import Invocation, UserAlias
from yggdrasil.db.session import get_session
from yggdrasil.execution import recalls, runner

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("runs")]

GROUP, USER, STRANGER = fresh_group(), 10001, 10002


@pytest.fixture
async def runs() -> None:
    now = datetime.now(UTC)
    async with get_session() as s:
        s.add_all(
            [
                UserAlias(group_id=GROUP, user_id=USER, name="旧名片", last_seen=now - timedelta(days=3)),
                UserAlias(group_id=GROUP, user_id=USER, name="新名片", last_seen=now),
                Invocation(group_id=GROUP, user_id=USER, handler="chat", created_at=now - timedelta(minutes=3)),
                Invocation(group_id=None, user_id=USER, handler="chat", created_at=now - timedelta(minutes=2)),
                Invocation(group_id=GROUP, user_id=STRANGER, handler="tldr", created_at=now - timedelta(minutes=1)),
            ]
        )


async def test_list_and_detail_name_the_requester(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/invocations")
    assert r.status_code == 200
    items = r.json()["items"]
    # Newest first: an unknown member and a private chat have no name; a renamed member shows the latest card.
    assert [(i["group_id"], i["user_id"], i["user_name"]) for i in items] == [
        (GROUP, STRANGER, ""),
        (None, USER, ""),
        (GROUP, USER, "新名片"),
    ]
    detail = (await client.get(f"/api/invocations/{items[2]['id']}")).json()
    assert detail["user_name"] == "新名片"


async def test_list_filters_by_caller_and_handler(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/invocations", params={"user_id": USER})
    body = r.json()
    # The caller's runs in any chat, private ones included; the total counts only those.
    assert [(i["group_id"], i["user_id"]) for i in body["items"]] == [(None, USER), (GROUP, USER)]
    assert body["total"] == 2
    tldr = (await client.get("/api/invocations", params={"handler": "tldr"})).json()
    assert [i["user_id"] for i in tldr["items"]] == [STRANGER]


async def test_callers_carry_every_name_latest_first(client: httpx.AsyncClient) -> None:
    # The latest caller first. USER also has a private run, which has no alias of its own.
    assert (await client.get("/api/invocations/callers")).json() == [
        {"user_id": STRANGER, "names": []},
        {"user_id": USER, "names": ["新名片", "旧名片"]},
    ]


async def test_stopping_reaches_only_a_run_that_is_going_in_this_process(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = (await client.get("/api/invocations")).json()["items"]
    done, lost, going = (uuid.UUID(i["id"]) for i in listed)
    async with get_session() as s:
        await s.execute(update(Invocation).where(Invocation.id == done).values(status="ok"))
        await s.execute(update(Invocation).where(Invocation.id.in_([lost, going])).values(status="running"))
    watch = recalls.Watch()
    monkeypatch.setitem(runner._running, going, cast(Any, SimpleNamespace(watch=watch)))  # pyright: ignore[reportPrivateUsage]

    assert (await client.post(f"/api/invocations/{uuid.uuid4()}/stop")).status_code == 404
    assert (await client.post(f"/api/invocations/{done}/stop")).status_code == 409
    # Its row says running, but no run of this process has it: the pod restarted under it.
    orphan = await client.post(f"/api/invocations/{lost}/stop")
    assert (orphan.status_code, "进程" in orphan.json()["detail"]) == (409, True)
    assert watch.stopped is None

    assert (await client.post(f"/api/invocations/{going}/stop")).json() == {"ok": True}
    assert (watch.stopped, watch.notice) == ("管理员在控制台终止", "这次回答被管理员终止了")
