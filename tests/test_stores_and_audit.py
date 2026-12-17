"""Phase 2 guarantees: audit/reload separation (A7), CLI validation (M30), and review expiry/audit (M23)."""

import argparse
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, select

from tests.support.groups import fresh_group
from yggdrasil import cli, runtime
from yggdrasil.audit import audited_write
from yggdrasil.db.models import Admin, ConfigAudit, Invocation, ReviewItem
from yggdrasil.db.session import get_session
from yggdrasil.moderation import review as review_mod
from yggdrasil.schema import BotReply, Section


async def test_cli_admin_add_rejects_non_numeric_qq() -> None:
    args = argparse.Namespace(kind="qq", value="123abc")
    with pytest.raises(SystemExit):
        await cli.admin_add(args)


@pytest.mark.db
async def test_audited_write_separates_reload_and_tolerates_publish_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    actor = f"test:{uuid.uuid4().hex[:8]}"
    published: list[str] = []

    async def fail_publish(reason: str) -> None:
        published.append(reason)
        raise RuntimeError("redis temporarily down")

    monkeypatch.setattr(runtime, "publish_change", fail_publish)
    try:
        # reload=False writes audit without attempting a snapshot reload broadcast.
        async with audited_write(actor, "topic", "close", "1", reload=False) as c:
            c.detail = {"ok": True}
        assert published == []

        # reload=True still commits even if Redis publish fails afterward.
        async with audited_write(actor, "group", "upsert", "10001", reload=True):
            pass
        assert published == ["group.upsert 10001"]

        async with get_session() as s:
            rows = (await s.scalars(select(ConfigAudit).where(ConfigAudit.actor == actor))).all()
        assert {(r.entity, r.action) for r in rows} == {("topic", "close"), ("group", "upsert")}
    finally:
        async with get_session() as s:
            await s.execute(delete(ConfigAudit).where(ConfigAudit.actor == actor))


@pytest.mark.db
async def test_cli_admin_add_normalizes_email_and_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    email = f"Test-{uuid.uuid4().hex[:8]}@Example.COM"
    lowered = email.lower()

    async def noop(_reason: str) -> None:
        return None

    monkeypatch.setattr(runtime, "publish_change", noop)
    try:
        await cli.admin_add(argparse.Namespace(kind="email", value=f"  {email}  "))
        await cli.admin_add(argparse.Namespace(kind="email", value=lowered))
        async with get_session() as s:
            row = await s.get(Admin, ("email", lowered))
            assert row is not None
            assert row.value == lowered
    finally:
        async with get_session() as s:
            await s.execute(delete(Admin).where(Admin.kind == "email", Admin.value == lowered))
            await s.execute(
                delete(ConfigAudit).where(ConfigAudit.actor == "cli", ConfigAudit.entity_id == f"email:{lowered}")
            )


@pytest.mark.db
async def test_review_expiry_updates_both_review_and_invocation() -> None:
    gid = fresh_group()
    inv_id = uuid.uuid4()
    reply = BotReply(mode="forward", sections=[Section(content="候选内容")])
    async with get_session() as s:
        s.add(
            Invocation(
                id=inv_id,
                group_id=gid,
                user_id=20001,
                handler="chat",
                request_text="问个问题",
                status="review",
                models=[],
                tokens_in=0,
                tokens_out=0,
                tokens_cached=0,
                tool_calls={},
            )
        )
        await s.flush()
        item = ReviewItem(
            invocation_id=inv_id,
            group_id=gid,
            user_id=20001,
            request_text="问个问题",
            reply=reply.model_dump(),
            verdict={"stage": "output", "verdict": "Controversial", "score": 0.6, "action": "review"},
            expires_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        s.add(item)
        await s.flush()
        review_id = item.id

    try:
        # Calling decide() on an expired review commits the expired state instead of rolling it back.
        with pytest.raises(review_mod.ReviewError, match="已过期"):
            await review_mod.decide(review_id, "reject", "qq:10001")
        async with get_session() as s:
            refreshed_item = await s.get(ReviewItem, review_id)
            refreshed_inv = await s.get(Invocation, inv_id)
            assert refreshed_item is not None
            assert refreshed_item.status == "expired"
            assert refreshed_inv is not None
            assert refreshed_inv.status == "expired"
    finally:
        async with get_session() as s:
            await s.execute(delete(ReviewItem).where(ReviewItem.id == review_id))
            await s.execute(delete(Invocation).where(Invocation.id == inv_id))
