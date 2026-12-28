"""The group's stored chat as a file for workspace code: ``media("chat?...")`` over the tool bridge."""

import asyncio
import csv
import gzip
import io
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.support.db import insert_message
from tests.support.qq import FakeQQ
from yggdrasil import relay
from yggdrasil.agent import bridge
from yggdrasil.memory import chat_log
from yggdrasil.memory.common import LOCAL_TZ
from yggdrasil.memory.privacy import set_opt_out
from yggdrasil.qq import client as qq_client
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.relay.grants import ToolScope
from yggdrasil.relay.server import Relay
from yggdrasil.runtime import Snapshot

GROUP, OTHER = 10001, 10002


@pytest.fixture
async def client(
    snapshot: Callable[..., Snapshot], monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[httpx.AsyncClient]:
    snapshot()
    bridge.register_bridge()
    monkeypatch.setattr(qq_client, "connected", FakeQQ)
    async with httpx.AsyncClient() as http:
        transport = httpx.ASGITransport(app=Relay(http).app())
        async with httpx.AsyncClient(transport=transport, base_url="http://relay.test") as c:
            yield c


async def _chat(client: httpx.AsyncClient, ref: str, *tools: str) -> httpx.Response:
    token = await relay.issue_token(
        group_id=GROUP,
        job_id="job1",
        models=[],
        max_input_tokens=0,
        max_output_tokens=0,
        ttl_s=600,
        scope=ToolScope(tools or ("search_history",), 20002, "inv-1", 30),
    )
    return await client.post("/v1/media", headers={"Authorization": f"Bearer {token}"}, json={"ref": ref})


async def _rows(client: httpx.AsyncClient, ref: str) -> list[dict[str, str]]:
    got = await _chat(client, ref)
    assert got.status_code == 200, got.text
    assert got.headers["x-ygg-file-name"] == "chat.csv.gz"
    return list(csv.DictReader(io.StringIO(gzip.decompress(got.content).decode(), newline="")))


async def test_a_run_that_cannot_search_the_chat_cannot_download_it(client: httpx.AsyncClient) -> None:
    refused = await _chat(client, "chat", "read_url")
    assert refused.status_code == 403
    assert "search_history" in refused.json()["error"]


@pytest.mark.parametrize(
    "query",
    [
        "day=7",  # a misspelt condition must not quietly mean "no condition"
        "days=0",
        "days=nan",
        "days=1e99",
        "days=7&since=2026-12-01",
        "since=2026",
        "since=2026-12-08&until=2026-12-01",
        "user=",
        "user=张三",
        "7",
    ],
)
async def test_conditions_it_does_not_understand_are_refused(client: httpx.AsyncClient, query: str) -> None:
    refused = await _chat(client, f"chat?{query}")
    assert refused.status_code == 422
    assert "chat?days=7&user=123,456" in refused.json()["error"]


def test_a_time_range_is_beijing_time_and_thirty_days_unless_said_otherwise() -> None:
    week = chat_log.parse("since=2026-12-01&until=2026-12-08T12:30")
    assert week.since == datetime(2026, 11, 30, 16, tzinfo=UTC)
    assert week.until == datetime(2026, 12, 8, 4, 30, tzinfo=UTC)
    assert chat_log.parse("days=2&until=2026-12-08").since == datetime(2026, 12, 6, tzinfo=LOCAL_TZ)
    default = chat_log.parse("")
    assert (default.until, default.users) == (None, None)
    assert abs(datetime.now(UTC) - timedelta(days=30) - default.since) < timedelta(minutes=1)


@pytest.mark.db
async def test_the_file_holds_what_the_group_said_and_nothing_it_should_not(client: httpx.AsyncClient) -> None:
    at = datetime(2026, 12, 1, 16, 30, tzinfo=UTC)
    # Prod, 2026-12-23: a name with a space could not be cut out of the text, and half of it became a frequent word.
    typed = '草，"真的"\n第二行'
    segments = [
        {"type": "mention", "data": {"user_id": 9, "name": "乙 爱猫"}},
        text_seg(typed),
        {"type": "image", "data": {}},
    ]
    # Stored newest first: the file is in the order things were said.
    await insert_message(GROUP, "对", user_id=2, sent_at=at + timedelta(minutes=1), qq_message_id=12, reply_to_qq_id=11)
    text = f"@乙 爱猫 {typed}[图片]"
    first = await insert_message(
        GROUP, text, user_id=1, sender_name="甲", sent_at=at, qq_message_id=11, segments=segments
    )
    await insert_message(GROUP, "撤回的", user_id=1, sent_at=at, qq_message_id=13, recalled=True)
    await insert_message(GROUP, "别记我", user_id=3, sent_at=at, qq_message_id=14)
    await insert_message(OTHER, "别的群", user_id=1, sent_at=at, qq_message_id=15)
    await set_opt_out(GROUP, 3, True)

    rows = await _rows(client, "chat?since=2026-12-01&until=2026-12-31")

    assert [(r["text"], r["said"], r["user_id"], r["reply_to"]) for r in rows] == [
        (text, typed, "1", ""),
        ("对", "对", "2", "11"),
    ]
    said = rows[0]
    assert (said["id"], said["qq_id"], said["name"], said["is_bot"]) == (str(first), "11", "甲", "0")
    assert said["time"] == "2026-12-02 00:30:00"  # Beijing time


@pytest.mark.db
async def test_only_the_asked_time_and_members(client: httpx.AsyncClient) -> None:
    now = datetime.now(UTC)
    for days, user in ((40, 1), (10, 1), (10, 2), (1, 1), (1, 2), (1, 3)):
        await insert_message(GROUP, f"{user}在{days}天前", user_id=user, sent_at=now - timedelta(days=days))
    assert len(await _rows(client, "chat")) == 5
    assert len(await _rows(client, "chat?days=50")) == 6
    assert [r["said"] for r in await _rows(client, "chat?days=20&user=1,3")] == ["1在10天前", "1在1天前", "3在1天前"]
    assert await _rows(client, "chat?user=4") == []


@pytest.mark.db
async def test_a_reader_that_goes_away_ends_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """A big export must not fill the bot's memory while nobody reads, nor go on once the reader has left."""
    monkeypatch.setattr(chat_log, "_CHUNKS", 1)
    now = datetime.now(UTC)
    for i in range(300):
        await insert_message(GROUP, "".join(chr(0x4E00 + (i * j) % 20000) for j in range(1, 900)), sent_at=now)
    before = asyncio.all_tasks()
    stream = chat_log.export(GROUP, chat_log.parse("days=2"))
    assert await anext(stream)
    [copying] = asyncio.all_tasks() - before
    await asyncio.sleep(0.2)
    assert not copying.done()  # waiting for the reader
    await stream.aclose()  # pyright: ignore[reportAttributeAccessIssue]
    await asyncio.wait([copying], timeout=5)
    assert copying.cancelled()
