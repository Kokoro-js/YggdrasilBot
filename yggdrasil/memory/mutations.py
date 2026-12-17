"""Audited domain mutations for memory (topics, glossary terms, profile facts).

Owned by ``yggdrasil.memory`` so both the admin API and the chat ``memory`` skill enforce the same lifecycle
invariants (``closed_at``, ``scored_at``, vector invalidation, glossary cache invalidation) without cross-importing.
"""

from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError
from sqlalchemy.sql.dml import Delete

from yggdrasil.audit import Conflict, audited_write, not_found
from yggdrasil.db.models import GlossaryTerm, MemoryVector, Topic, UserProfileFact

_glossary_hooks: list[Callable[[int], None]] = []


def on_glossary_change(fn: Callable[[int], None]) -> None:
    """Register a callback invoked with ``group_id`` after any glossary write commits (e.g. cache invalidation)."""
    if fn not in _glossary_hooks:
        _glossary_hooks.append(fn)


def _notify_glossary(group_id: int) -> None:
    for fn in _glossary_hooks:
        fn(group_id)


def _drop_glossary_vectors(term_id: int) -> Delete:
    return delete(MemoryVector).where(MemoryVector.kind == "glossary", MemoryVector.ref_id == term_id)


async def archive_topic(topic_id: int, *, archived: bool, actor: str) -> Topic:
    """Archive (hide from the agent) or restore one topic. Archiving an open topic also ends it."""
    async with audited_write(actor, "topic", "archive" if archived else "restore", topic_id, reload=False) as c:
        t = await c.session.get(Topic, topic_id)
        if t is None:
            raise not_found("话题")
        if archived:
            if t.status == "open":
                t.closed_at = datetime.now(UTC)
            t.status = "archived"
        elif t.status == "archived":
            # Profiles skip archived topics; a restored one is new to them (see Topic.closed_at). The restore
            # also counts as its curation review, so the hourly curation won't archive it again.
            t.status, t.closed_at = "closed", datetime.now(UTC)
            t.scored_at = t.scored_at or datetime.now(UTC)
        await c.session.flush()
        await c.session.refresh(t)
        c.session.expunge(t)
    return t


async def close_topic(topic_id: int, *, actor: str) -> Topic:
    """End one open topic now: requests stop listing it as ongoing, history search still finds it."""
    async with audited_write(actor, "topic", "close", topic_id, reload=False) as c:
        t = await c.session.get(Topic, topic_id)
        if t is None:
            raise not_found("话题")
        if t.status != "open":
            raise Conflict("这个话题已经结束了")
        t.status, t.closed_at = "closed", datetime.now(UTC)
        await c.session.flush()
        await c.session.refresh(t)
        c.session.expunge(t)
    return t


async def create_glossary_term(
    group_id: int, term: str, definition: str, aliases: list[str], *, actor: str
) -> GlossaryTerm:
    try:
        async with audited_write(actor, "glossary", "create", reload=False) as c:
            g = GlossaryTerm(
                group_id=group_id,
                term=term.strip(),
                aliases=[a.strip() for a in aliases if a.strip()],
                definition=definition.strip(),
                examples=[],
                source="admin",
                locked=True,
                confidence=1.0,
            )
            c.session.add(g)
            await c.session.flush()
            await c.session.refresh(g)
            c.entity_id, c.detail = str(g.id), {"group_id": g.group_id, "term": g.term}
            c.session.expunge(g)
    except IntegrityError as e:
        raise Conflict(f"群 {group_id} 已有词条 {term}") from e
    _notify_glossary(group_id)
    return g


async def update_glossary_term(
    term_id: int, group_id: int, term: str, definition: str, aliases: list[str], *, actor: str
) -> GlossaryTerm:
    old_group_id: int | None = None
    try:
        async with audited_write(actor, "glossary", "update", term_id, reload=False) as c:
            g = await c.session.get(GlossaryTerm, term_id)
            if g is None:
                raise not_found("词条")
            old_group_id = g.group_id
            c.detail = {"before": {"term": g.term, "definition": g.definition, "aliases": list(g.aliases)}}
            g.group_id = group_id
            g.term = term.strip()
            g.aliases = [a.strip() for a in aliases if a.strip()]
            g.definition = definition.strip()
            g.source = "admin"
            g.locked = True
            await c.session.execute(_drop_glossary_vectors(term_id))
            await c.session.flush()
            await c.session.refresh(g)
            c.session.expunge(g)
    except IntegrityError as e:
        raise Conflict(f"群 {group_id} 已有词条 {term}") from e
    _notify_glossary(group_id)
    if old_group_id is not None and old_group_id != group_id:
        _notify_glossary(old_group_id)
    return g


async def delete_glossary_term(term_id: int, *, actor: str) -> None:
    group_id: int | None = None
    async with audited_write(actor, "glossary", "delete", term_id, reload=False) as c:
        g = await c.session.get(GlossaryTerm, term_id)
        if g is None:
            raise not_found("词条")
        group_id = g.group_id
        c.detail = {"group_id": g.group_id, "term": g.term, "definition": g.definition}
        await c.session.execute(_drop_glossary_vectors(term_id))
        await c.session.delete(g)
    if group_id is not None:
        _notify_glossary(group_id)


async def restore_profile_fact(group_id: int, user_id: int, fact_id: int, *, actor: str) -> UserProfileFact:
    """Bring an archived fact back; it is locked, so curation never archives it again."""
    async with audited_write(actor, "profile_fact", "restore", fact_id, reload=False) as c:
        f = await c.session.get(UserProfileFact, fact_id)
        if f is None or f.group_id != group_id or f.user_id != user_id:
            raise not_found("事实")
        if f.archived_at is None:
            raise Conflict("这条事实没有归档")
        c.detail = {"group_id": group_id, "fact": f.fact, "archive_reason": f.archive_reason}
        f.archived_at, f.archive_reason, f.locked = None, None, True
        await c.session.flush()
        await c.session.refresh(f)
        c.session.expunge(f)
    return f
