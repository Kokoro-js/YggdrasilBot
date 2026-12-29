"""The invocation log names who asked, by their latest group card; a running invocation can be stopped."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from sqlalchemy import update

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from yggdrasil.core.db.models import Invocation, UserAlias
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import Snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.runs.execution import recalls, runner
from yggdrasil.runs.execution.admission import admitted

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


async def test_a_refused_request_is_listed_with_the_blocked_ones(
    client: httpx.AsyncClient, snapshot: Callable[..., Snapshot]
) -> None:
    async def answered(_watch: recalls.Watch) -> str:
        return "ok"

    settings = Settings.model_validate({"ratelimit": {"user_per_minute": 1}})
    snapshot()
    for message_id in (1, 2):
        asked = incoming(f"问题 {message_id}", group_id=GROUP, user_id=USER, message_id=message_id, to_me=True)
        await admitted(FakeQQ(), asked, "chat", settings, answered, superuser=False, repeat=None)

    body = (await client.get("/api/invocations", params={"status": "blocked"})).json()
    [row] = body["items"]  # the first one passed: its run, not the limits, would have recorded it
    assert (row["status"], row["request_text"], row["error"]) == ("ratelimited", "问题 2", "这个人一分钟内请求太多")
    assert (await client.get("/api/invocations", params={"status": "running"})).json()["total"] == 3
    assert (await client.get("/api/invocations", params={"status": "ratelimited"})).status_code == 422
    transcript = (await client.get(f"/api/invocations/{row['id']}/transcript")).json()
    assert transcript["entries"][-1]["text"] == "被限流：这个人一分钟内请求太多"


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
