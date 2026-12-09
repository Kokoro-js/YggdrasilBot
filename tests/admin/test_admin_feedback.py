"""The feedback page's API against the local database: the list with the answer a remark is about, and handling."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest
from sqlalchemy import delete

from tests.admin.helpers import ADMIN
from tests.support.groups import fresh_group
from yggdrasil.db.models import Feedback, Invocation
from yggdrasil.db.session import get_session

pytestmark = pytest.mark.db

GROUP = fresh_group()
NOW = datetime.now(UTC)


@dataclass
class Rows:
    answer: UUID  # the run whose answer the complaint is about
    complaint: int
    wish: int


@pytest.fixture
async def rows() -> AsyncIterator[Rows]:
    def run(minutes: float, **kw: object) -> Invocation:
        created = NOW - timedelta(minutes=minutes)
        return Invocation(group_id=GROUP, user_id=20001, handler="tldr", status="ok", created_at=created, **kw)

    # QQ message ids repeat: an older run answered with the same id, and a later run did too.
    stale, answer, later = run(60 * 24 * 30, reply_qq_message_id=77), run(10, reply_qq_message_id=77), run(1)
    later.reply_qq_message_id = 77
    recorder = run(5)
    async with get_session() as s:
        s.add_all([stale, answer, later, recorder])
        await s.flush()
        complaint = Feedback(
            created_at=NOW - timedelta(minutes=5),
            group_id=GROUP,
            user_id=20002,
            invocation_id=recorder.id,
            about_qq_message_id=77,
            kind="answer",
            summary="总结漏了重点",
            quote="漏了最重要的一条",
        )
        wish = Feedback(
            created_at=NOW - timedelta(minutes=3), group_id=GROUP, user_id=20003, kind="wish", summary="想要按人分组"
        )
        s.add_all([complaint, wish])
        await s.flush()
        ids = Rows(answer.id, complaint.id, wish.id)
    yield ids
    async with get_session() as s:
        await s.execute(delete(Feedback).where(Feedback.group_id == GROUP))
        await s.execute(delete(Invocation).where(Invocation.group_id == GROUP))


async def test_the_list_is_newest_first_and_links_the_answer_a_remark_is_about(
    client: httpx.AsyncClient, rows: Rows
) -> None:
    r = await client.get("/api/feedback", params={"group_id": GROUP})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    wish, complaint = body["items"]
    assert (wish["id"], wish["kind"]) == (rows.wish, "wish")
    assert (wish["about_invocation_id"], wish["invocation_id"]) == (None, None)
    assert (complaint["id"], complaint["quote"], complaint["status"]) == (rows.complaint, "漏了最重要的一条", "open")
    # Of the runs that answered with that message id, the newest one before the remark.
    assert complaint["about_invocation_id"] == str(rows.answer)
    only = await client.get("/api/feedback", params={"group_id": GROUP, "kind": "answer"})
    assert [item["id"] for item in only.json()["items"]] == [rows.complaint]


async def test_a_remark_is_marked_handled_with_a_note_and_can_be_opened_again(
    client: httpx.AsyncClient, rows: Rows
) -> None:
    done = await client.post(f"/api/feedback/{rows.wish}/handle", json={"status": "done", "note": " 已排期 "})
    assert done.status_code == 200
    handled = done.json()
    assert (handled["status"], handled["note"], handled["handled_by"]) == ("done", "已排期", ADMIN)
    assert handled["handled_at"] is not None
    still_open = await client.get("/api/feedback", params={"group_id": GROUP, "status": "open"})
    assert [item["id"] for item in still_open.json()["items"]] == [rows.complaint]

    again = await client.post(f"/api/feedback/{rows.wish}/handle", json={"status": "open", "note": "已排期"})
    assert (again.json()["status"], again.json()["note"], again.json()["handled_by"]) == ("open", "已排期", None)
    assert again.json()["handled_at"] is None

    # Not feedback at all (a model's stray call): out of the open list, kept, and found by its own filter.
    junk = await client.post(f"/api/feedback/{rows.complaint}/handle", json={"status": "invalid", "note": "模型误记"})
    assert (junk.json()["status"], junk.json()["handled_by"]) == ("invalid", ADMIN)
    assert (await client.get("/api/feedback", params={"group_id": GROUP, "status": "open"})).json()["total"] == 1
    only = await client.get("/api/feedback", params={"group_id": GROUP, "status": "invalid"})
    assert [item["id"] for item in only.json()["items"]] == [rows.complaint]

    assert (await client.post("/api/feedback/0/handle", json={"status": "done"})).status_code == 404
    # ``unverified`` is the tool's to set: a row cannot be put back there.
    for status in ("gone", "unverified"):
        assert (await client.post(f"/api/feedback/{rows.wish}/handle", json={"status": status})).status_code == 422
    assert (await client.get("/api/feedback", params={"group_id": GROUP, "status": "unverified"})).json()["total"] == 0
