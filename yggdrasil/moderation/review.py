"""Held replies: stored as ReviewItem, sent to superusers by private message, decided by them.

Superusers answer in private chat (``通过 R12`` / ``拒绝 R12`` / ``改 R12 新内容``; trigger words are
configurable) or from the dashboard. State lives in the database, so restarts don't lose reviews.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select, update

from yggdrasil.audit import audited_write
from yggdrasil.core.log import LOGGER
from yggdrasil.db.models import ConfigAudit, Invocation, ReviewItem
from yggdrasil.db.session import get_session
from yggdrasil.delivery import private
from yggdrasil.delivery.forward import send_forward
from yggdrasil.delivery.send import send_text
from yggdrasil.moderation.guard import Verdict
from yggdrasil.people import member_label
from yggdrasil.qq import segments as seg
from yggdrasil.qq.client import QQ, connected
from yggdrasil.qq.model import Node
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.schema import BotReply

pending_count = 0
# Longer than any one send with its picture uploads and retries.
_SEND_LIMIT = timedelta(minutes=15)


class ReviewError(Exception):
    pass


def parse_review_id(raw: str) -> int:
    raw = raw.strip().lstrip("#").upper().removeprefix("R")
    if not raw.isdigit():
        raise ReviewError(f"无效的审核编号：{raw}")
    return int(raw)


async def create_review(
    qq: QQ,
    *,
    invocation_id: UUID | None,
    group_id: int,
    user_id: int,
    trigger_qq_message_id: int | None,
    request_text: str,
    reply: BotReply,
    verdict: Verdict,
    expire_minutes: int,
) -> int:
    async with get_session() as session:
        item = ReviewItem(
            invocation_id=invocation_id,
            group_id=group_id,
            user_id=user_id,
            trigger_qq_message_id=trigger_qq_message_id,
            request_text=request_text[:4000],
            reply=reply.model_dump(),
            verdict=verdict.as_dict(),
            expires_at=datetime.now(UTC) + timedelta(minutes=expire_minutes),
        )
        session.add(item)
        await session.flush()
        review_id = item.id

    ident = await identity(qq)
    group = snapshot().groups.get(group_id)
    who = await member_label(group_id, user_id)
    header = (
        f"待审核 R{review_id}\n群：{group.name if group else ''}({group_id})  发起人：{who}\n"
        f"判定：{verdict.verdict} {verdict.score:.2f} {'、'.join(verdict.categories) or ''}\n"
        f"{expire_minutes} 分钟内回复：通过 R{review_id} / 拒绝 R{review_id} / 改 R{review_id} 新内容"
    )
    nodes = [
        Node(ident.self_id, ident.nickname, [seg.text(header)]),
        Node(ident.self_id, ident.nickname, [seg.text("【请求】\n" + request_text[:1500])]),
        Node(ident.self_id, ident.nickname, [seg.text("【候选回复】\n" + reply.full_text()[:3000])]),
    ]
    for uid in snapshot().superusers:
        try:
            await qq.send_forward(group_id=None, user_id=uid, nodes=nodes)
            message_id = await qq.send(group_id=None, user_id=uid, segments=[seg.text(header)])
            await private.keep(uid, header, is_self=True, message_id=message_id)
        except Exception as e:
            LOGGER.warning("review notify to {} failed: {}", uid, e)
    await refresh_pending()
    return review_id


async def list_reviews(
    *, status: str | None = None, group_id: int | None = None, limit: int = 50, offset: int = 0
) -> tuple[list[ReviewItem], int]:
    cond = [ReviewItem.status == status] if status else []
    if group_id is not None:
        cond.append(ReviewItem.group_id == group_id)
    async with get_session() as s:
        total = int(await s.scalar(select(func.count()).select_from(ReviewItem).where(*cond)) or 0)
        rows = (
            await s.scalars(select(ReviewItem).where(*cond).order_by(ReviewItem.id.desc()).limit(limit).offset(offset))
        ).all()
        for r in rows:
            s.expunge(r)
        return list(rows), total


async def decide(review_id: int, action: str, actor: str, edited_text: str | None = None) -> ReviewItem:
    """approve | reject | edit. Claims in a short transaction, sends outside it, then finalises with audit."""
    if action not in ("approve", "reject", "edit"):
        raise ReviewError(f"未知操作：{action}")
    if action == "edit" and not (edited_text or "").strip():
        raise ReviewError("修改需要附带新内容")

    expired = False
    qq = connected()
    group_id = user_id = 0
    trigger_qq_message_id: int | None = None
    reply_raw: dict[str, object] = {}

    # 1) Short claim transaction: validate, handle expiry/reject immediately, or mark "sending" before QQ I/O.
    async with get_session() as session:
        item = await session.get(ReviewItem, review_id, with_for_update=True)
        if item is None:
            raise ReviewError(f"R{review_id} 不存在")
        if item.status != "pending":
            raise ReviewError(f"R{review_id} 已经是 {item.status}")
        if item.expires_at < datetime.now(UTC):
            item.status = "expired"
            if item.invocation_id is not None:
                await session.execute(
                    update(Invocation)
                    .where(Invocation.id == item.invocation_id, Invocation.status == "review")
                    .values(status="expired")
                )
            expired = True
        elif action == "reject":
            item.status = "rejected"
            item.decided_by = actor
            item.decided_at = datetime.now(UTC)
            if item.invocation_id is not None:
                await session.execute(
                    update(Invocation).where(Invocation.id == item.invocation_id).values(status="rejected")
                )
            session.add(
                ConfigAudit(
                    actor=actor,
                    entity="review",
                    entity_id=str(review_id),
                    action="reject",
                    detail={"status": "rejected", "edited": False},
                )
            )
            await session.flush()
            await session.refresh(item)
            session.expunge(item)
        else:
            if qq is None:
                raise ReviewError("bot 未连接，无法发送")
            item.status = "sending"
            item.decided_by = actor
            item.decided_at = datetime.now(UTC)
            group_id, user_id = item.group_id, item.user_id
            trigger_qq_message_id = item.trigger_qq_message_id
            reply_raw = dict(item.reply)

    if expired:
        await refresh_pending()
        raise ReviewError(f"R{review_id} 已过期")
    if action == "reject":
        await refresh_pending()
        return item

    # 2) Send outside any DB transaction so slow/retried QQ sends never hold a row lock or pooled connection.
    assert qq is not None
    try:
        ident = await identity(qq)
        settings = snapshot().settings(group_id)
        if action == "edit":
            sent_id = await send_text(
                qq,
                group_id=group_id,
                user_id=user_id,
                reply_to=trigger_qq_message_id,
                text=edited_text or "",
                self_id=ident.self_id,
                nickname=ident.nickname,
            )
        else:
            reply = BotReply.model_validate(reply_raw)
            sent_id = await send_forward(
                qq,
                group_id=group_id,
                user_id=user_id,
                reply=reply,
                meta_text=f"⚙ 已由管理员审核通过（R{review_id}）",
                cfg=settings.interaction,
                self_id=ident.self_id,
                nickname=ident.nickname,
            )
    except Exception:
        async with get_session() as session:
            await session.execute(
                update(ReviewItem)
                .where(ReviewItem.id == review_id, ReviewItem.status == "sending")
                .values(status="pending", decided_by=None, decided_at=None)
            )
        raise

    # 3) Short finalise transaction with audit row in the same commit.
    async with audited_write(actor, "review", action, review_id, reload=False) as c:
        row = await c.session.get(ReviewItem, review_id, with_for_update=True)
        if row is None:
            raise ReviewError(f"R{review_id} 不存在")
        row.status = "approved"
        row.decided_by = actor
        row.decided_at = datetime.now(UTC)
        if row.invocation_id is not None:
            await c.session.execute(
                update(Invocation)
                .where(Invocation.id == row.invocation_id)
                .values(status="ok", reply_qq_message_id=sent_id)
            )
        c.detail = {"status": row.status, "edited": action == "edit"}
        await c.session.flush()
        await c.session.refresh(row)
        c.session.expunge(row)
    await refresh_pending()
    return row


async def refresh_pending() -> int:
    global pending_count
    async with get_session() as session:
        pending_count = int(
            await session.scalar(select(func.count()).select_from(ReviewItem).where(ReviewItem.status == "pending"))
            or 0
        )
    return pending_count


async def expire_once() -> int:
    """Expire overdue pending reviews and mark their invocations expired as well."""
    async with get_session() as session:
        res = await session.execute(
            update(ReviewItem)
            .where(ReviewItem.status == "pending", ReviewItem.expires_at < func.now())
            .values(status="expired")
            .returning(ReviewItem.invocation_id)
        )
        inv_ids = [inv_id for (inv_id,) in res.all() if inv_id is not None]
        if inv_ids:
            await session.execute(
                update(Invocation)
                .where(Invocation.id.in_(inv_ids), Invocation.status == "review")
                .values(status="expired")
            )
    await refresh_pending()
    return len(inv_ids)


async def settle_interrupted() -> int:
    """Reviews whose send never reported back (the process died in it) count as approved: QQ may well have the
    message, and sending it again could post it twice."""
    async with get_session() as session:
        res = await session.execute(
            update(ReviewItem)
            .where(ReviewItem.status == "sending", ReviewItem.decided_at < datetime.now(UTC) - _SEND_LIMIT)
            .values(status="approved")
            .returning(ReviewItem.id, ReviewItem.invocation_id, ReviewItem.decided_by)
        )
        settled = res.all()
        for review_id, invocation_id, actor in settled:
            LOGGER.warning("review R{} was cut off while sending; taken as sent", review_id)
            if invocation_id is not None:
                await session.execute(
                    update(Invocation)
                    .where(Invocation.id == invocation_id, Invocation.status == "review")
                    .values(status="ok")
                )
            session.add(
                ConfigAudit(
                    actor=actor,
                    entity="review",
                    entity_id=str(review_id),
                    action="approve",
                    detail={"status": "approved", "interrupted": True},
                )
            )
    return len(settled)


async def expire_loop() -> None:
    while True:
        try:
            await expire_once()
            await settle_interrupted()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("review expiry pass failed")
        await asyncio.sleep(60)
