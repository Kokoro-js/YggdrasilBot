"""Importing a group's history (``yggdrasil.backfill``): what is stored already is told apart page by page."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from tests.support.db import insert_message, purge_groups
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from yggdrasil import backfill
from yggdrasil.db.models import Message as StoredMessage
from yggdrasil.db.session import get_session
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Message, Sender

GROUP, SELF, MEMBER = fresh_group(), 10001, 20001


@pytest.fixture
async def group() -> AsyncIterator[int]:
    await purge_groups(GROUP)
    yield GROUP
    await purge_groups(GROUP)


def _said(message_id: int, at: datetime, text: str) -> Message:
    return Message(message_id, GROUP, Sender(MEMBER, "阿明"), int(at.timestamp()), [seg.text(text)])


def _history(*pages: list[Message]) -> FakeQQ:
    """A connection whose group history is ``pages``, newest first; nothing after them."""
    left = list(pages)

    def history(**_: Any) -> list[Message]:
        return left.pop(0) if left else []

    return FakeQQ({"history": history}, self_id=SELF)


@pytest.mark.db
async def test_only_what_is_missing_is_imported(group: int, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    minute = timedelta(minutes=1)
    await insert_message(group, "早就存了", user_id=MEMBER, sent_at=now - 3 * minute, qq_message_id=101)
    # A protocol's message ids repeat over time: this one is an older message that happens to carry id 105.
    await insert_message(group, "很久以前", user_id=MEMBER, sent_at=now - 40 * minute, qq_message_id=105)
    qq = _history(
        [
            _said(105, now - minute, "新的，和旧消息撞了号"),
            _said(103, now - 2 * minute, "新的"),
            _said(101, now - 3 * minute, "早就存了"),
        ]
    )
    monkeypatch.setattr(backfill.qq_client, "connected", lambda: qq)
    monkeypatch.setattr(backfill, "_PAUSE_S", 0)

    assert await backfill.backfill(group) == 2

    async with get_session() as s:
        rows = await s.scalars(select(StoredMessage.plain_text).where(StoredMessage.group_id == group))
        assert sorted(rows) == sorted(["早就存了", "很久以前", "新的，和旧消息撞了号", "新的"])


async def test_a_backfill_that_dies_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # Nobody awaits the task: unreported, the gap it was to fill would go unnoticed.
    async def dies(_group_id: int, *, before: datetime | None = None) -> int:
        raise RuntimeError(f"statement timeout before {before}")

    monkeypatch.setattr(backfill, "backfill", dies)
    errors: list[str] = []
    sink = backfill.LOGGER.add(lambda line: errors.append(line.record["message"]), level="ERROR")
    try:
        assert backfill.request_backfill(GROUP)
        await asyncio.sleep(0.01)
    finally:
        backfill.LOGGER.remove(sink)

    assert errors == [f"backfill-{GROUP} failed"]
