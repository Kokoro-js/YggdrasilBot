"""Audited writes and their reload signal, ``admin add`` on the command line, and held replies that run out or are cut
off while they are sent."""

import argparse
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from tests.support.groups import fresh_group
from yggdrasil.app import cli
from yggdrasil.core import runtime
from yggdrasil.core.audit import audited_write
from yggdrasil.core.db.models import Admin, ConfigAudit, Invocation, ReviewItem
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.moderation import review as review_mod


async def test_cli_admin_add_rejects_non_numeric_qq() -> None:
    args = argparse.Namespace(kind="qq", value="123abc")
    with pytest.raises(SystemExit):
        await cli.admin_add(args)


@pytest.mark.db
async def test_audited_write_separates_reload_and_tolerates_publish_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    published: list[str] = []

    async def fail_publish(reason: str) -> None:
        published.append(reason)
        raise RuntimeError("redis temporarily down")

    monkeypatch.setattr(runtime, "publish_change", fail_publish)
    # reload=False writes audit without attempting a snapshot reload broadcast.
    async with audited_write("test", "topic", "close", "1", reload=False) as c:
        c.detail = {"ok": True}
    assert published == []

    # reload=True still commits even if Redis publish fails afterward.
    async with audited_write("test", "group", "upsert", "10001", reload=True):
        pass
    assert published == ["group.upsert 10001"]

    async with get_session() as s:
        rows = (await s.scalars(select(ConfigAudit).order_by(ConfigAudit.id))).all()
    assert [(r.entity, r.action) for r in rows] == [("topic", "close"), ("group", "upsert")]


@pytest.mark.db
async def test_cli_admin_add_normalizes_email_and_is_idempotent() -> None:
    await cli.admin_add(argparse.Namespace(kind="email", value="  Test@Example.COM  "))
    await cli.admin_add(argparse.Namespace(kind="email", value="test@example.com"))
    async with get_session() as s:
        assert [(a.kind, a.value) for a in await s.scalars(select(Admin))] == [("email", "test@example.com")]


async def _review(**fields: Any) -> tuple[int, uuid.UUID]:
    """A held reply with its invocation in review; returns both ids."""
    gid, inv_id = fresh_group(), uuid.uuid4()
    async with get_session() as s:
        s.add(Invocation(id=inv_id, group_id=gid, user_id=20001, handler="chat", status="review"))
        await s.flush()
        item = ReviewItem(
            invocation_id=inv_id,
            group_id=gid,
            user_id=20001,
            reply={},
            verdict={},
            **{"expires_at": datetime.now(UTC) + timedelta(hours=1), **fields},
        )
        s.add(item)
        await s.flush()
        return item.id, inv_id


async def _statuses(review_id: int, inv_id: uuid.UUID) -> tuple[str, str]:
    async with get_session() as s:
        item, inv = await s.get(ReviewItem, review_id), await s.get(Invocation, inv_id)
        assert item is not None
        assert inv is not None
        return item.status, inv.status


@pytest.mark.db
async def test_a_review_cut_off_while_sending_counts_as_sent() -> None:
    now = datetime.now(UTC)
    cut_off = await _review(status="sending", decided_by="qq:10001", decided_at=now - timedelta(hours=1))
    under_way = await _review(status="sending", decided_by="qq:10001", decided_at=now)
    await review_mod.settle_interrupted()
    assert await _statuses(*cut_off) == ("approved", "ok")
    assert await _statuses(*under_way) == ("sending", "review")
    async with get_session() as s:
        [audited] = await s.scalars(select(ConfigAudit))
    assert (audited.actor, audited.entity_id) == ("qq:10001", str(cut_off[0]))
    assert audited.detail == {"status": "approved", "interrupted": True}


@pytest.mark.db
async def test_review_expiry_updates_both_review_and_invocation() -> None:
    review_id, inv_id = await _review(expires_at=datetime.now(UTC) - timedelta(minutes=5))

    # Calling decide() on an expired review commits the expired state instead of rolling it back.
    with pytest.raises(review_mod.ReviewError, match="已过期"):
        await review_mod.decide(review_id, "reject", "qq:10001")
    assert await _statuses(review_id, inv_id) == ("expired", "expired")
