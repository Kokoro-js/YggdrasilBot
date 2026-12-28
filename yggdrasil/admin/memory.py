"""Memory browser: topics, daily digests, glossary, user profiles, pipeline watermarks."""

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, exists, func, or_, select, true, update

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import NEEDS_CONFIRM, Ok, Page, PersonOut, change, not_found, people_out
from yggdrasil.db.models import (
    DailyDigest,
    GlossaryTerm,
    Message,
    PipelineState,
    Topic,
    UserAlias,
    UserProfile,
    UserProfileFact,
)
from yggdrasil.db.session import get_session
from yggdrasil.memory import mutations, topics
from yggdrasil.memory.privacy import HAS_CONTENT, forget_user
from yggdrasil.people import all_names_in_groups, names_in_groups

router = APIRouter(prefix="/memory", tags=["memory"])


class TopicOut(BaseModel):
    id: int
    group_id: int
    title: str
    summary: str
    keywords: list[str]
    participants: list[int]
    participant_names: list[str] = Field(
        description="participants 各人在本群最新的群名片或昵称，顺序相同；没见过的为空串"
    )
    start_at: datetime
    end_at: datetime
    msg_count: int
    status: str
    dirty: bool
    importance: int | None = Field(description="整理任务给的重要度 1–5；未评分为空")
    importance_reason: str | None
    weight: float | None = Field(description="重要度 × 规模系数（消息数、参与人数）；未评分为空")


def _topic_out(t: Topic, names: dict[tuple[int, int], str]) -> TopicOut:
    return TopicOut(
        id=t.id,
        group_id=t.group_id,
        title=t.title,
        summary=t.summary,
        keywords=list(t.keywords),
        participants=list(t.participants),
        participant_names=[names.get((t.group_id, u), "") for u in t.participants],
        start_at=t.start_at,
        end_at=t.end_at,
        msg_count=t.msg_count,
        status=t.status,
        dirty=t.dirty,
        importance=t.importance,
        importance_reason=t.importance_reason,
        weight=t.weight,
    )


async def _topics_out(rows: Sequence[Topic]) -> list[TopicOut]:
    names = await names_in_groups((t.group_id, u) for t in rows for u in t.participants)
    return [_topic_out(t, names) for t in rows]


@router.get("/topics")
async def list_topics(
    group_id: int | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    status: Literal["open", "closed", "archived"] | None = None,
    q: str | None = None,
    user_id: int | None = None,
    min_messages: int | None = Query(None, ge=0),
    max_messages: int | None = Query(None, ge=0),
    min_participants: int | None = Query(None, ge=0),
    max_participants: int | None = Query(None, ge=0),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[TopicOut]:
    cond: list[ColumnElement[bool]] = []
    if group_id is not None:
        cond.append(Topic.group_id == group_id)
    if since is not None:
        cond.append(Topic.end_at >= since)
    if until is not None:
        cond.append(Topic.start_at <= until)
    if status is not None:
        cond.append(Topic.status == status)
    if q:
        like = f"%{q}%"
        cond.append(
            or_(
                Topic.title.ilike(like),
                Topic.summary.ilike(like),
                func.array_to_string(Topic.keywords, " ").ilike(like),
            )
        )
    if user_id is not None:
        cond.append(Topic.participants.contains([user_id]))
    ranges = (
        (Topic.msg_count, min_messages, max_messages),
        (func.cardinality(Topic.participants), min_participants, max_participants),
    )
    for column, low, high in ranges:
        if low is not None:
            cond.append(column >= low)
        if high is not None:
            cond.append(column <= high)
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(Topic).where(*cond)) or 0
        rows = await s.scalars(select(Topic).where(*cond).order_by(Topic.start_at.desc()).limit(limit).offset(offset))
        found = rows.all()
    return Page[TopicOut](items=await _topics_out(found), total=total)


@router.get("/topics/participants")
async def list_topic_participants(group_id: int | None = None) -> list[PersonOut]:
    """Everyone in a topic (of one group, if given), the latest to talk first: the options of the topic list's
    participant filter."""
    members = func.unnest(Topic.participants).table_valued("user_id").render_derived()
    user_id = members.c.user_id
    query = select(user_id).select_from(Topic).join(members, true()).group_by(user_id)
    if group_id is not None:
        query = query.where(Topic.group_id == group_id)
    async with get_session() as s:
        user_ids = (await s.scalars(query.order_by(func.max(Topic.end_at).desc()))).all()
    return await people_out(user_ids)


class ArchiveIn(BaseModel):
    archived: bool


@router.post("/topics/{topic_id}/archive")
async def archive_topic(topic_id: int, body: ArchiveIn, actor: Actor) -> TopicOut:
    """Archive (hide from the agent) or restore one topic. Archiving an open topic also ends it."""
    return (await _topics_out([await mutations.archive_topic(topic_id, archived=body.archived, actor=actor)]))[0]


@router.post("/topics/{topic_id}/close")
async def close_topic(topic_id: int, actor: Actor) -> TopicOut:
    """End one open topic now: requests stop listing it as ongoing, history search still finds it."""
    return (await _topics_out([await mutations.close_topic(topic_id, actor=actor)]))[0]


class GroupRef(BaseModel):
    group_id: int


class ArchiveSmallOut(BaseModel):
    archived: int


@router.post("/topics/archive-small", openapi_extra=NEEDS_CONFIRM)
async def archive_small_topics(body: GroupRef, actor: Actor) -> ArchiveSmallOut:
    """Apply the group's current archive thresholds (size and curation weight) to its finished topics."""
    async with change(actor, "topic", "archive_small", body.group_id, reload=False) as c:
        n = await topics.archive_closed(c.session, body.group_id)
        c.detail = {"group_id": body.group_id, "archived": n}
    return ArchiveSmallOut(archived=n)


class CloseOpenOut(BaseModel):
    closed: int


@router.post("/topics/close-open", openapi_extra=NEEDS_CONFIRM)
async def close_open_topics(body: GroupRef, actor: Actor) -> CloseOpenOut:
    """End every open topic of the group now."""
    async with change(actor, "topic", "close_open", body.group_id, reload=False) as c:
        result = await c.session.execute(
            update(Topic)
            .where(Topic.group_id == body.group_id, Topic.status == "open")
            .values(status="closed", closed_at=func.now())
        )
        n = result.rowcount or 0  # pyright: ignore[reportAttributeAccessIssue]
        c.detail = {"group_id": body.group_id, "closed": n}
    return CloseOpenOut(closed=n)


class DigestOut(BaseModel):
    id: int
    group_id: int
    day: date
    summary: str
    topic_ids: list[int]


@router.get("/digests")
async def list_digests(
    group_id: int | None = None,
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[DigestOut]:
    cond = [DailyDigest.group_id == group_id] if group_id is not None else []
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(DailyDigest).where(*cond)) or 0
        rows = await s.scalars(
            select(DailyDigest).where(*cond).order_by(DailyDigest.day.desc()).limit(limit).offset(offset)
        )
        items = [
            DigestOut(id=d.id, group_id=d.group_id, day=d.day, summary=d.summary, topic_ids=list(d.topic_ids))
            for d in rows.all()
        ]
    return Page[DigestOut](items=items, total=total)


class GlossaryOut(BaseModel):
    id: int
    group_id: int
    term: str
    aliases: list[str]
    definition: str
    examples: list[Any]
    first_seen: datetime | None
    last_seen: datetime | None
    hits: int
    confidence: float
    locked: bool
    source: str
    updated_at: datetime


class GlossaryIn(BaseModel):
    group_id: int
    term: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    definition: str = Field(min_length=1)


class LockIn(BaseModel):
    locked: bool


def _glossary_out(g: GlossaryTerm) -> GlossaryOut:
    return GlossaryOut(
        id=g.id,
        group_id=g.group_id,
        term=g.term,
        aliases=list(g.aliases),
        definition=g.definition,
        examples=list(g.examples),
        first_seen=g.first_seen,
        last_seen=g.last_seen,
        hits=g.hits,
        confidence=g.confidence,
        locked=g.locked,
        source=g.source,
        updated_at=g.updated_at,
    )


@router.get("/glossary")
async def list_glossary(
    group_id: int | None = None,
    q: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[GlossaryOut]:
    cond = []
    if group_id is not None:
        cond.append(GlossaryTerm.group_id == group_id)
    if q:
        like = f"%{q}%"
        cond.append(or_(GlossaryTerm.term.ilike(like), GlossaryTerm.definition.ilike(like)))
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(GlossaryTerm).where(*cond)) or 0
        rows = await s.scalars(
            select(GlossaryTerm)
            .where(*cond)
            .order_by(GlossaryTerm.locked.desc(), GlossaryTerm.hits.desc(), GlossaryTerm.id)
            .limit(limit)
            .offset(offset)
        )
        items = [_glossary_out(g) for g in rows.all()]
    return Page[GlossaryOut](items=items, total=total)


@router.post("/glossary")
async def create_glossary_term(body: GlossaryIn, actor: Actor) -> GlossaryOut:
    return _glossary_out(
        await mutations.create_glossary_term(body.group_id, body.term, body.definition, body.aliases, actor=actor)
    )


@router.put("/glossary/{term_id}")
async def update_glossary_term(term_id: int, body: GlossaryIn, actor: Actor) -> GlossaryOut:
    return _glossary_out(
        await mutations.update_glossary_term(
            term_id, body.group_id, body.term, body.definition, body.aliases, actor=actor
        )
    )


@router.post("/glossary/{term_id}/lock")
async def lock_glossary_term(term_id: int, body: LockIn, actor: Actor) -> GlossaryOut:
    async with change(actor, "glossary", "lock" if body.locked else "unlock", term_id, reload=False) as c:
        g = await c.session.get(GlossaryTerm, term_id)
        if g is None:
            raise not_found("词条")
        g.locked = body.locked
        await c.session.flush()
        await c.session.refresh(g)
    return _glossary_out(g)


@router.delete("/glossary/{term_id}")
async def delete_glossary_term(term_id: int, actor: Actor) -> Ok:
    await mutations.delete_glossary_term(term_id, actor=actor)
    return Ok()


class ProfileOut(BaseModel):
    group_id: int
    user_id: int
    display_name: str
    former_names: list[str] = Field(description="在本群用过的其他群名片、昵称，最新的在前")
    summary: str
    interests: list[str]
    traits: list[str]
    opted_out: bool
    updated_at: datetime


class FactOut(BaseModel):
    id: int
    fact: str
    source_msg_ids: list[int]
    created_at: datetime
    importance: int | None = Field(description="重要度 1–5（画像更新或整理任务给的）；未评分为空")
    weight: float | None = Field(description="重要度，佐证消息多的略高；排序时还会按时间衰减")
    archived_at: datetime | None = Field(description="归档时间；归档的事实 agent 和画像更新都看不到")
    archive_reason: str | None = Field(
        description="low 重要度低于阈值，duplicate 与另一条重复，cap 超出每人上限，outdated 被新消息推翻，"
        "manual 有人要求拿掉"
    )
    locked: bool = Field(description="管理员恢复过，或有人要求记下、改写过：整理任务不再归档它")


class ProfileDetail(ProfileOut):
    facts: list[FactOut]


def _fact_out(f: UserProfileFact) -> FactOut:
    return FactOut(
        id=f.id,
        fact=f.fact,
        source_msg_ids=list(f.source_msg_ids),
        created_at=f.created_at,
        importance=f.importance,
        weight=f.weight,
        archived_at=f.archived_at,
        archive_reason=f.archive_reason,
        locked=f.locked,
    )


def _profile_out(p: UserProfile, names: dict[tuple[int, int], list[str]]) -> ProfileOut:
    return ProfileOut(
        group_id=p.group_id,
        user_id=p.user_id,
        display_name=p.display_name,
        former_names=[n for n in names.get((p.group_id, p.user_id), []) if n != p.display_name],
        summary=p.summary,
        interests=list(p.interests),
        traits=list(p.traits),
        opted_out=p.opted_out,
        updated_at=p.updated_at,
    )


@router.get("/profiles")
async def list_profiles(
    group_id: int | None = None,
    q: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ProfileOut]:
    # An emptied row only remembers that the profile was forgotten (``memory.privacy``): nothing to list.
    cond: list[ColumnElement[bool]] = [or_(UserProfile.opted_out, HAS_CONTENT)]
    if group_id is not None:
        cond.append(UserProfile.group_id == group_id)
    if q:
        conds: list[ColumnElement[bool]] = [
            UserProfile.display_name.ilike(f"%{q}%"),
            UserProfile.summary.ilike(f"%{q}%"),
            exists().where(
                UserAlias.group_id == UserProfile.group_id,
                UserAlias.user_id == UserProfile.user_id,
                UserAlias.name.ilike(f"%{q}%"),
            ),
        ]
        if q.isdigit():
            conds.append(UserProfile.user_id == int(q))
        cond.append(or_(*conds))
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(UserProfile).where(*cond)) or 0
        rows = await s.scalars(
            select(UserProfile).where(*cond).order_by(UserProfile.updated_at.desc()).limit(limit).offset(offset)
        )
        found = rows.all()
    names = await all_names_in_groups((p.group_id, p.user_id) for p in found)
    return Page[ProfileOut](items=[_profile_out(p, names) for p in found], total=total)


@router.get("/profiles/{group_id}/{user_id}")
async def get_profile(group_id: int, user_id: int) -> ProfileDetail:
    async with get_session() as s:
        p = await s.get(UserProfile, (group_id, user_id))
        if p is None:
            raise not_found("画像")
        facts = await s.scalars(
            select(UserProfileFact)
            .where(UserProfileFact.group_id == group_id, UserProfileFact.user_id == user_id)
            .order_by(
                UserProfileFact.archived_at.is_not(None),
                UserProfileFact.weight.desc().nulls_last(),
                UserProfileFact.id.desc(),
            )
        )
        fact_items = [_fact_out(f) for f in facts.all()]
    names = await all_names_in_groups([(group_id, user_id)])
    return ProfileDetail(**_profile_out(p, names).model_dump(), facts=fact_items)


@router.delete("/profiles/{group_id}/{user_id}", openapi_extra=NEEDS_CONFIRM)
async def delete_profile(group_id: int, user_id: int, actor: Actor) -> Ok:
    # As 忘记我 does it: the row stays, with the member's opt-out (``memory.privacy.forget_user``).
    counts = await forget_user(group_id, user_id)
    if not counts["profiles"] and not counts["facts"]:
        raise not_found("画像")
    async with change(actor, "profile", "delete", f"{group_id}:{user_id}", reload=False) as c:
        c.detail = counts
    return Ok()


@router.delete("/profiles/{group_id}/{user_id}/facts/{fact_id}")
async def delete_profile_fact(group_id: int, user_id: int, fact_id: int, actor: Actor) -> Ok:
    async with change(actor, "profile_fact", "delete", fact_id, reload=False) as c:
        f = await c.session.get(UserProfileFact, fact_id)
        if f is None or f.group_id != group_id or f.user_id != user_id:
            raise not_found("事实")
        c.detail = {"group_id": group_id, "fact": f.fact}
        await c.session.delete(f)
    return Ok()


@router.post("/profiles/{group_id}/{user_id}/facts/{fact_id}/restore")
async def restore_profile_fact(group_id: int, user_id: int, fact_id: int, actor: Actor) -> FactOut:
    """Bring an archived fact back; it is locked, so curation never archives it again."""
    return _fact_out(await mutations.restore_profile_fact(group_id, user_id, fact_id, actor=actor))


class PipelineOut(BaseModel):
    pipeline: str
    group_id: int
    last_msg_id: int
    backlog: int = Field(description="水位之后的新消息数（上限 10000）")
    state: dict[str, Any]
    updated_at: datetime


@router.get("/pipelines")
async def list_pipelines() -> list[PipelineOut]:
    async with get_session() as s:
        rows = (await s.scalars(select(PipelineState).order_by(PipelineState.pipeline, PipelineState.group_id))).all()
        out = []
        for p in rows:
            capped = (
                select(Message.id)
                .where(Message.group_id == p.group_id, Message.id > p.last_msg_id)
                .limit(10000)
                .subquery()
            )
            backlog = await s.scalar(select(func.count()).select_from(capped)) or 0
            out.append(
                PipelineOut(
                    pipeline=p.pipeline,
                    group_id=p.group_id,
                    last_msg_id=p.last_msg_id,
                    backlog=backlog,
                    state=dict(p.state),
                    updated_at=p.updated_at,
                )
            )
    return out
