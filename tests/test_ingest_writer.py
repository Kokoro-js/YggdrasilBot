from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy.exc import DBAPIError

from yggdrasil.core.db import partitions
from yggdrasil.domain.chat.writer import IncomingMessage, IngestWriter, clean_sender_name, strip_nul


def test_snowluma_protobuf_card_becomes_plain_name():
    # Seen in prod: a rich group card passed through as raw protobuf; the NUL stalled all ingest.
    assert clean_sender_name("\x12\nAlice | \n\x0c\n\nsuffix\x10\x00") == "Alice | suffix"


def test_nul_removed_from_nested_segments_but_newlines_kept():
    segments = [{"type": "text", "data": {"text": "a\x00b\nc"}}, {"type": "node", "data": {"content": ["x\x00"]}}]
    assert strip_nul(segments) == [
        {"type": "text", "data": {"text": "ab\nc"}},
        {"type": "node", "data": {"content": ["x"]}},
    ]


def _said(n: int) -> IncomingMessage:
    return IncomingMessage(1, 2, n, None, datetime.now(UTC), "阿明", [{"type": "text", "data": {"text": str(n)}}])


def _refused(sqlstate: str) -> DBAPIError:
    """What a write raises when Postgres answers with ``sqlstate``."""
    cause = Exception("postgres said no")
    cause.sqlstate = sqlstate  # pyright: ignore[reportAttributeAccessIssue]
    return DBAPIError("INSERT INTO messages", {}, cause)


def _writer(monkeypatch: pytest.MonkeyPatch, fails: Any) -> tuple[IngestWriter, list[int]]:
    """A writer whose database stores a batch unless ``fails(batch)`` gives the error to raise."""
    writer, stored = IngestWriter(), list[int]()

    async def write(batch: list[IncomingMessage]) -> None:
        if (error := fails(batch)) is not None:
            raise error
        stored.extend(m.qq_message_id for m in batch)

    monkeypatch.setattr(writer, "_write", write)
    for n in range(1, 8):
        writer.submit(_said(n))
    return writer, stored


@pytest.mark.parametrize("error", [_refused("22021"), ValueError("a segment nobody can read")])
async def test_a_message_that_can_never_be_stored_does_not_hold_up_the_rest(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    # Prod, 2026-11: one group card with a NUL in it was retried at the head of the queue and stopped all ingestion.
    writer, stored = _writer(monkeypatch, lambda batch: error if any(m.qq_message_id == 3 for m in batch) else None)

    assert await writer.flush() == 6
    assert stored == [1, 2, 4, 5, 6, 7]  # the others, in the order they were said
    assert writer.pending == 0


async def test_while_the_database_is_away_everything_waits_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    down = [True]
    writer, stored = _writer(monkeypatch, lambda _batch: _refused("57P01") if down[0] else None)

    with pytest.raises(DBAPIError):
        await writer.flush()
    assert (stored, writer.pending) == ([], 7)  # nothing is given up over an outage

    await writer.settle()  # a reader does not fail over it either
    down[0] = False
    assert await writer.flush() == 7
    assert stored == [1, 2, 3, 4, 5, 6, 7]


async def test_a_partition_counts_as_made_only_once_its_transaction_is_committed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(partitions, "_known", set[str]())
    ran: list[str] = []

    class Connection:
        async def execute(self, statement: Any) -> None:
            ran.append(str(statement))

    conn, month = Connection(), datetime(2019, 3, 5, tzinfo=UTC)
    made = await partitions.ensure_month(conn, month)  # pyright: ignore[reportArgumentType]
    assert made == "messages_2019_03"
    # That transaction was rolled back: the next write has to make the partition again.
    assert await partitions.ensure_month(conn, month) == made  # pyright: ignore[reportArgumentType]
    partitions.confirm_months([made])
    assert await partitions.ensure_month(conn, month) is None  # pyright: ignore[reportArgumentType]
    assert len(ran) == 2
