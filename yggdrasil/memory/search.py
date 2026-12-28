"""Read API over group memory, used by the bot's agent tools and context assembly.

Every query is scoped to one group and excludes recalled messages.
"""

import math
import re
from collections.abc import Collection, Hashable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import Row, and_, bindparam, func, or_, select, text, tuple_
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from yggdrasil.core.log import LOGGER
from yggdrasil.db.base import EMBED_DIM
from yggdrasil.db.models import GlossaryTerm, Message, Topic, UserProfile, UserProfileFact
from yggdrasil.db.session import get_session
from yggdrasil.llm import registry
from yggdrasil.memory.common import decay, fact_rank
from yggdrasil.memory.vectors import query_text
from yggdrasil.runtime import snapshot

RRF_K = 60
BM25_TOP = 50
VECTOR_TOP = 30
RERANK_POOL = 40
RERANK_MAX_CHARS = 1200
RECENT_CAP = 300
QQ_ID_LOOKBACK = timedelta(days=7)
GLOSSARY_MAX_DISTANCE = 0.45
PROFILE_FACTS = 10
# Vector hits that share no word with the query need this cosine similarity (qwen3-embedding-0.6b on prod data:
# unrelated chunks top out around 0.52, related ones without the query's words start near 0.62).
SEMANTIC_MIN_SIMILARITY = 0.6
HIT_MAX_CHARS = 800  # what one hit shows the model
EXCERPT_MESSAGE_CHARS = 300  # one chat line inside a chunk excerpt
_CHUNK_LINE = re.compile(r"^\[\d{2}-\d{2} \d{2}:\d{2}\] ", re.MULTILINE)  # a message's first line in chunk text
# Topic hits rank by similarity × (1 + TOPIC_WEIGHT_SPREAD · log2(curation weight with decay / pivot)): of two
# topics matching about as well, the more important one goes first. Unscored topics are neutral.
TOPIC_WEIGHT_PIVOT = 5.0  # an average topic (50 messages, 9 people) of importance 3
TOPIC_WEIGHT_SPREAD = 0.05


@dataclass(frozen=True, slots=True)
class MessageView:
    id: int
    qq_message_id: int
    sent_at: datetime
    user_id: int
    sender_name: str
    text: str
    reply_to_qq_id: int | None
    is_self: bool
    segments: list[dict[str, Any]] | None = None  # loaded by the chat-history readers (CHAT_COLUMNS) only


@dataclass(frozen=True, slots=True)
class HistoryHit:
    kind: str  # message | chunk | topic | digest
    ref_id: int
    text: str
    when: datetime
    score: float
    msg_id: int | None = None
    user_id: int | None = None
    sender_name: str | None = None
    media: bool = False
    """A message with images, files, forwards or cards: only its own hit gives them handles."""
    span: tuple[int, int, datetime, datetime] | None = None
    """A chunk's first and last message id and its start and end time."""


@dataclass(frozen=True, slots=True)
class TopicView:
    id: int
    title: str
    summary: str
    keywords: list[str]
    participants: list[int]
    start_at: datetime
    end_at: datetime
    msg_count: int


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    id: int
    term: str
    aliases: list[str]
    definition: str
    confidence: float
    locked: bool


@dataclass(frozen=True, slots=True)
class ProfileView:
    user_id: int
    display_name: str
    summary: str
    interests: list[str]
    traits: list[str]
    facts: list[str]
    updated_at: datetime


VIEW_COLUMNS = (
    Message.id,
    Message.qq_message_id,
    Message.sent_at,
    Message.user_id,
    Message.sender_name,
    Message.plain_text,
    Message.reply_to_qq_id,
    Message.is_self,
)
# Readers whose output the agent sees: the raw segments too, so attachments can get handles.
CHAT_COLUMNS = (*VIEW_COLUMNS, Message.segments)


def _view(row: Row[Any] | Sequence[Any]) -> MessageView:
    return MessageView(*row)


def _visible(group_id: int) -> tuple[Any, ...]:
    return (Message.group_id == group_id, Message.recalled.is_(False))


# --- raw messages -----------------------------------------------------------------------------


async def recent_messages(
    group_id: int, *, limit: int = 40, minutes: int = 0, since: datetime | None = None
) -> list[MessageView]:
    """The last ``limit`` messages, extended to everything from the last ``minutes`` minutes
    (capped at 300), none sent before ``since``. Chronological."""
    newest_first = select(*CHAT_COLUMNS).where(*_visible(group_id)).order_by(Message.sent_at.desc(), Message.id.desc())
    if since is not None:
        newest_first = newest_first.where(Message.sent_at >= since)
    async with get_session() as session:
        rows = list((await session.execute(newest_first.limit(limit))).all()) if limit > 0 else []
        if minutes > 0:
            window = datetime.now(UTC) - timedelta(minutes=minutes)
            windowed = await session.execute(newest_first.where(Message.sent_at >= window).limit(RECENT_CAP))
            seen = {r[0] for r in rows}
            rows.extend(r for r in windowed.all() if r[0] not in seen)
    views = sorted((_view(r) for r in rows), key=lambda v: (v.sent_at, v.id))
    return views[-max(limit, RECENT_CAP) :]


async def messages_around(group_id: int, message_id: int, before: int = 10, after: int = 10) -> list[MessageView]:
    """Context window around a message (included unless recalled). Chronological."""
    async with get_session() as session:
        anchor = await session.scalar(
            select(Message.sent_at).where(Message.id == message_id, Message.group_id == group_id)
        )
        if anchor is None:
            return []
        key = tuple_(Message.sent_at, Message.id)
        base = select(*CHAT_COLUMNS).where(*_visible(group_id))
        older = await session.execute(
            base.where(key < tuple_(anchor, message_id))
            .order_by(Message.sent_at.desc(), Message.id.desc())
            .limit(before)
        )
        newer = await session.execute(
            base.where(key >= tuple_(anchor, message_id)).order_by(Message.sent_at, Message.id).limit(after + 1)
        )
        rows = [*reversed(older.all()), *newer.all()]
    return [_view(r) for r in rows]


async def messages_after(
    group_id: int, after_id: int | None, since: datetime, *, limit: int = RECENT_CAP
) -> list[MessageView]:
    """The newest ``limit`` messages sent since ``since`` and newer than ``#after_id`` (when given). Chronological."""
    query = select(*CHAT_COLUMNS).where(*_visible(group_id), Message.sent_at >= since)
    if after_id is not None:
        query = query.where(Message.id > after_id)
    async with get_session() as session:
        rows = await session.execute(query.order_by(Message.sent_at.desc(), Message.id.desc()).limit(limit))
    return sorted(map(_view, rows), key=lambda v: (v.sent_at, v.id))


async def find_by_qq_id(group_id: int, qq_message_id: int) -> MessageView | None:
    """Resolve a QQ message id (OneBot ids are hashes that repeat over time, so only the last 7 days are searched)."""
    since = datetime.now(UTC) - QQ_ID_LOOKBACK
    async with get_session() as session:
        row = (
            await session.execute(
                select(*CHAT_COLUMNS)
                .where(*_visible(group_id), Message.qq_message_id == qq_message_id, Message.sent_at >= since)
                .order_by(Message.sent_at.desc())
                .limit(1)
            )
        ).first()
    return _view(row) if row else None


async def find_by_qq_ids(group_id: int, qq_message_ids: Collection[int]) -> dict[int, MessageView]:
    """:func:`find_by_qq_id` for many ids in one query: the newest message for each id found."""
    if not qq_message_ids:
        return {}
    since = datetime.now(UTC) - QQ_ID_LOOKBACK
    async with get_session() as session:
        rows = await session.execute(
            select(*CHAT_COLUMNS)
            .where(*_visible(group_id), Message.qq_message_id.in_(list(qq_message_ids)), Message.sent_at >= since)
            .order_by(Message.sent_at)
        )
    return {v.qq_message_id: v for v in map(_view, rows)}  # ascending, so the newest wins


async def message_segments(group_id: int, ids: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
    """Raw segments of these messages (recalled ones left out)."""
    if not ids:
        return {}
    async with get_session() as session:
        rows = await session.execute(
            select(Message.id, Message.segments).where(*_visible(group_id), Message.id.in_(list(ids)))
        )
    return {r[0]: r[1] for r in rows}


async def replied_to(group_id: int, ids: Sequence[int]) -> dict[int, MessageView]:
    """The message each of these messages replies to, keyed by the replying message's id. QQ ids repeat over time,
    so it is the newest message with that QQ id in the 7 days before the reply; recalled ones are left out."""
    if not ids:
        return {}
    target = aliased(Message)
    stmt = (
        select(Message.id, *(getattr(target, c.key) for c in VIEW_COLUMNS))
        .join(
            target,
            and_(
                target.group_id == group_id,
                target.recalled.is_(False),
                target.qq_message_id == Message.reply_to_qq_id,
                target.sent_at.between(Message.sent_at - QQ_ID_LOOKBACK, Message.sent_at),
                target.id != Message.id,
            ),
        )
        .where(*_visible(group_id), Message.id.in_(list(ids)))
        .ext(distinct_on(Message.id))
        .order_by(Message.id, target.sent_at.desc())
    )
    async with get_session() as session:
        rows = await session.execute(stmt)
    return {r[0]: _view(r[1:]) for r in rows}


# --- hybrid history search --------------------------------------------------------------------


def rrf_fuse[K: Hashable](rankings: Sequence[Sequence[K]], k: int = RRF_K) -> list[tuple[K, float]]:
    """Reciprocal rank fusion: ``score(d) = Σ 1 / (k + rank)`` with 1-based ranks.

    Duplicates within one ranking count once (best rank). Ties keep first-seen order.
    """
    scores: dict[K, float] = {}
    for ranking in rankings:
        seen: set[K] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# Segments that become handles (normalize's attachments).
_MEDIA_PATH = (
    '$[*] ? (@.type == "image" || @.type == "file" || @.type == "forward" || @.type == "light_app"'
    ' || @.type == "video" || @.type == "record")'
)
_MENTION_PATH = '$[*] ? (@.type == "mention" && @.data.user_id == $u)'


def _involves(m: str) -> str:
    """SQL condition: message ``m`` was said by ``:u``, mentions them, or replies to a message of theirs in group
    ``:g`` (a message with the replied-to QQ id in the 7 days before the reply, as in :func:`replied_to`)."""
    return (
        f"({m}.user_id = :u"
        f" OR jsonb_path_exists({m}.segments, '{_MENTION_PATH}', jsonb_build_object('u', CAST(:u AS bigint)))"
        " OR EXISTS (SELECT 1 FROM messages r WHERE r.group_id = :g AND NOT r.recalled AND r.user_id = :u"
        f" AND r.qq_message_id = {m}.reply_to_qq_id AND r.id <> {m}.id"
        f" AND r.sent_at BETWEEN {m}.sent_at - INTERVAL '{QQ_ID_LOOKBACK.days} days' AND {m}.sent_at))"
    )


async def _messages(
    session: AsyncSession,
    group_id: int,
    query: str | None,
    since: datetime | None,
    until: datetime | None,
    user_id: int | None,
    limit: int,
) -> list[HistoryHit]:
    """Message hits: the best BM25 matches of ``query``, or without a query the newest messages."""
    conds = ["group_id = :g", "recalled = false"]
    params: dict[str, Any] = {"g": group_id, "lim": limit}
    score, order = "0", "sent_at DESC, id DESC"
    if query is not None:
        conds.append("plain_text ||| :q")
        params["q"] = query
        score, order = "pdb.score(id)", "score DESC, id DESC"
    if since is not None:
        conds.append("sent_at >= :since")
        params["since"] = since
    if until is not None:
        conds.append("sent_at < :until")
        params["until"] = until
    if user_id is not None:
        conds.append(_involves("messages"))
        params["u"] = user_id
    sql = (
        f"SELECT id, sent_at, user_id, sender_name, plain_text, {score} AS score, "
        f"jsonb_path_exists(segments, '{_MEDIA_PATH}') AS media FROM messages "
        f"WHERE {' AND '.join(conds)} ORDER BY {order} LIMIT :lim"
    )
    rows = (await session.execute(text(sql), params)).all()
    return [
        HistoryHit(
            "message", r.id, r.plain_text, r.sent_at, float(r.score), r.id, r.user_id, r.sender_name, bool(r.media)
        )
        for r in rows
    ]


async def _query_vector(query: str) -> tuple[int, list[float]] | None:
    space = snapshot().embed_space
    if space is None or space.dim != EMBED_DIM:
        return None
    [vec] = await registry.embed([query_text(space.model, query)], provider_id=space.provider_id, model=space.model)
    return space.id, vec


_VECTOR_SQL = """
SELECT v.kind, v.ref_id, v.embedding <=> CAST(:qv AS halfvec) AS dist,
       COALESCE(c.text, t.title || E'\\n' || t.summary, d.summary) AS body,
       COALESCE(c.start_at, t.start_at, d.day::timestamp AT TIME ZONE 'Asia/Shanghai') AS at,
       t.weight, c.first_msg_id, c.last_msg_id, c.end_at
FROM memory_vectors v
LEFT JOIN message_chunks c ON v.kind = 'chunk' AND c.id = v.ref_id
LEFT JOIN topics t ON v.kind = 'topic' AND t.id = v.ref_id AND t.status <> 'archived'
LEFT JOIN daily_digests d ON v.kind = 'digest' AND d.id = v.ref_id
WHERE v.group_id = :g AND v.space_id = :s AND v.kind IN ('chunk', 'topic', 'digest')
  AND COALESCE(c.id, t.id, d.id) IS NOT NULL
"""


async def _vector(
    session: AsyncSession,
    group_id: int,
    space_id: int,
    vec: list[float],
    since: datetime | None,
    until: datetime | None,
    user_id: int | None,
) -> list[HistoryHit]:
    conds: list[str] = []
    params: dict[str, Any] = {"qv": vec, "g": group_id, "s": space_id, "lim": VECTOR_TOP}
    if since is not None:
        conds.append("COALESCE(c.end_at, t.end_at, (d.day + 1)::timestamp AT TIME ZONE 'Asia/Shanghai') >= :since")
        params["since"] = since
    if until is not None:  # a chunk must have ended before it: one running past it holds the asking message
        conds.append("COALESCE(c.end_at, t.start_at, d.day::timestamp AT TIME ZONE 'Asia/Shanghai') < :until")
        params["until"] = until
    if user_id is not None:
        conds.append(
            f"((v.kind = 'chunk' AND EXISTS (SELECT 1 FROM messages m WHERE m.group_id = :g AND {_involves('m')}"
            " AND NOT m.recalled AND m.id BETWEEN c.first_msg_id AND c.last_msg_id"
            " AND m.sent_at BETWEEN c.start_at AND c.end_at))"
            " OR (v.kind = 'topic' AND :u = ANY(t.participants)))"
        )
        params["u"] = user_id
    sql = _VECTOR_SQL + "".join(f"  AND {c}\n" for c in conds) + "ORDER BY dist LIMIT :lim"
    await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    stmt = text(sql).bindparams(bindparam("qv", type_=HALFVEC(EMBED_DIM)))
    rows = (await session.execute(stmt, params)).all()
    half_life = snapshot().settings(group_id).memory.weight_half_life_days
    now = datetime.now(UTC)
    hits = [
        HistoryHit(
            r.kind,
            r.ref_id,
            r.body,
            r.at,
            1.0 - float(r.dist),
            span=(r.first_msg_id, r.last_msg_id, r.at, r.end_at) if r.kind == "chunk" else None,
        )
        for r in rows
    ]
    factors = [_topic_factor(r.weight, now - r.at, half_life) for r in rows]
    # Scores stay plain similarities (SEMANTIC_MIN_SIMILARITY applies to them); only the order counts the weight.
    order = sorted(range(len(hits)), key=lambda i: -hits[i].score * factors[i])
    return [hits[i] for i in order]


def _topic_factor(weight: float | None, age: timedelta, half_life_days: float) -> float:
    if weight is None:
        return 1.0
    ranked = max(weight * decay(age, half_life_days), 0.1)
    return 1 + TOPIC_WEIGHT_SPREAD * math.log2(ranked / TOPIC_WEIGHT_PIVOT)


async def _rerank(query: str, hits: list[HistoryHit], top_k: int) -> list[HistoryHit] | None:
    try:
        ranked = await registry.rerank(query, [h.text[:RERANK_MAX_CHARS] for h in hits], top_n=top_k)
    except registry.TaskNotConfigured:
        return None
    except Exception as e:
        LOGGER.warning("rerank failed, keeping fused order: {!r}", e)
        return None
    return [replace(hits[i], score=score) for i, score in ranked[:top_k] if 0 <= i < len(hits)]


# Asking words: they say what kind of answer is wanted, not what was said, and match unrelated lines.
_QUESTION_WORDS = frozenset(
    "是谁 谁 谁说 什么 啥 怎么 怎么样 怎样 咋 为什么 为啥 为何 哪个 哪些 哪里 哪儿 多少 几 吗 呢 吧 啊 呀 了 的"
    " 是 有 有没有 没有 说 说过 提过 提到 讲 讲过 过 一下 知道 记得 有人 谁提".split()
)


async def _query_words(session: AsyncSession, query: str) -> list[str]:
    """The query's words as the BM25 index tokenizes them (jieba, lowercased), without punctuation and, unless
    nothing else is left, without asking words."""
    rows = await session.scalars(text("SELECT unnest(CAST(CAST(:q AS pdb.jieba) AS text[]))"), {"q": query})
    words = list(dict.fromkeys(w for w in rows if any(c.isalnum() for c in w)))
    return [w for w in words if w not in _QUESTION_WORDS] or words


def _terms(words: Sequence[str]) -> list[str]:
    """The words that excerpts are cut around: one-character words only when there is nothing else."""
    return [w for w in words if len(w) > 1] or list(words)


def _covered(hits: list[HistoryHit]) -> list[HistoryHit]:
    """``hits`` without the message hits that a chunk hit among them shows whole, as one of its excerpt lines (ids
    and times both inside the chunk: backfilled messages get newer ids). Messages with attachments stay: only their
    own hit gives the attachments handles and the message its ``#id``."""
    chunks = [(h.span, {line[_said(line) :] for line in h.text.split("\n")}) for h in hits if h.span]

    def shown(m: HistoryHit) -> bool:
        said = m.text.strip()
        return any(
            lo <= m.ref_id <= hi and start <= m.when <= end and said in lines for (lo, hi, start, end), lines in chunks
        )

    return [h for h in hits if h.kind != "message" or h.media or not shown(h)]


def _clip(s: str, limit: int) -> str:
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _around(s: str, terms: Sequence[str], limit: int, start: int = 0) -> str:
    """``s`` within ``limit`` characters, showing its first query word from ``start`` on (``s[:start]``, e.g. a chat
    line's time and sender, always stays), ``…`` marking the cuts."""
    if len(s) <= limit:
        return s
    low = s.lower()
    found = [(i, len(w)) for w in terms if (i := low.find(w, start)) >= 0]
    room = limit - start - 2  # what is left between the head and the two ``…``
    if not found or room < 20 or sum(min(found)) <= limit - 1:
        return _clip(s, limit)
    pos = min(found)[0]
    end = min(len(s), max(start, pos - room // 3) + room)
    begin = max(start, end - room)
    return s[:start] + ("…" if begin > start else "") + s[begin:end] + ("…" if end < len(s) else "")


def _said(line: str) -> int:
    """Where what was said starts in a chat line (after ``[time] who: ``)."""
    return line.find(": ") + 2 if ": " in line else 0


def _excerpt(chunk: str, terms: Sequence[str]) -> str | None:
    """The chunk's chat lines that contain query words, each with the lines next to it and ``…`` for the gaps,
    within ``HIT_MAX_CHARS``; the lines with the most distinct words go in first. None: no line has one."""
    starts = [m.start() for m in _CHUNK_LINE.finditer(chunk)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    full = [chunk[a:b].strip() for a, b in zip(starts, [*starts[1:], len(chunk)])]
    # Words count over whole messages (what was said, not who said it); long ones are cut around their match.
    words = [sum(w in line[_said(line) :].lower() for w in terms) for line in full]
    lines = [_around(line, terms, EXCERPT_MESSAGE_CHARS, _said(line)) for line in full]
    ranked = sorted((i for i, n in enumerate(words) if n), key=lambda i: -words[i])
    keep: set[int] = set()
    size = 0
    for i in ranked:
        added = {j for j in (i - 1, i, i + 1) if 0 <= j < len(lines)} - keep
        cost = sum(len(lines[j]) + 1 for j in added)
        if keep and size + cost > HIT_MAX_CHARS:
            break
        keep |= added
        size += cost
    if not keep:
        return None
    out: list[str] = []
    for j in sorted(keep):
        if out and j - 1 not in keep:
            out.append("…")
        out.append(lines[j])
    return _clip("\n".join(out), HIT_MAX_CHARS)


def _shown(hit: HistoryHit, terms: Sequence[str]) -> HistoryHit | None:
    """A vector hit as the model sees it: a chunk cut down to its lines with query words, topics and digests as is.
    Hits without any query word stay only when the vectors are close (None: dropped)."""
    if hit.kind == "chunk":
        excerpt = _excerpt(hit.text, terms)
        if excerpt is not None:
            return replace(hit, text=excerpt)
    elif any(w in hit.text.lower() for w in terms):
        return replace(hit, text=_around(hit.text, terms, HIT_MAX_CHARS))
    if hit.score < SEMANTIC_MIN_SIMILARITY:
        return None
    return replace(hit, text=_clip(hit.text, HIT_MAX_CHARS))


async def search_history(
    group_id: int,
    query: str,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    user_id: int | None = None,
    top_k: int = 12,
) -> list[HistoryHit]:
    """BM25 over messages + vectors over chunks/topics/digests, RRF-fused, then reranked if a rerank route exists.

    ``until`` excludes messages from then on and chunks running past it (pass the asking message's time).
    ``user_id`` keeps what involves that person: messages they said, that mention them or that reply to them, the
    chunks holding such messages and the topics they took part in. With it and no query: their newest messages.
    """
    query = query.strip()
    if top_k <= 0 or (not query and user_id is None):
        return []
    if not query:
        async with get_session() as session:
            newest = await _messages(session, group_id, None, since, until, user_id, top_k)
        return [replace(h, text=_clip(h.text, HIT_MAX_CHARS)) for h in newest]
    try:
        qv = await _query_vector(query)
    except Exception as e:
        LOGGER.warning("query embedding failed, BM25 only: {!r}", e)
        qv = None
    async with get_session() as session:
        words = await _query_words(session, query)
        # BM25 gets the content words only: "XX 是谁" must not match every line that asks who someone is.
        lexical = await _messages(session, group_id, " ".join(words) or query, since, until, user_id, BM25_TOP)
        terms = _terms(words)
        semantic = await _vector(session, group_id, *qv, since, until, user_id) if qv else []
    lexical = [replace(h, text=_around(h.text, terms, HIT_MAX_CHARS)) for h in lexical]
    semantic = [s for h in semantic if (s := _shown(h, terms))]
    by_key = {(h.kind, h.ref_id): h for h in (*semantic, *lexical)}
    fused = rrf_fuse([[(h.kind, h.ref_id) for h in lexical], [(h.kind, h.ref_id) for h in semantic]])
    pool = [replace(by_key[key], score=score) for key, score in fused[: max(RERANK_POOL, top_k)]]
    if len(pool) > 1:
        reranked = await _rerank(query, pool, top_k)
        if reranked is not None:
            return _covered(reranked)
    # Only a chunk that is returned may stand in for a message.
    return _covered(pool[:top_k])


# --- topics, glossary, profiles ---------------------------------------------------------------


def _topic_view(t: Topic) -> TopicView:
    return TopicView(
        t.id, t.title, t.summary, list(t.keywords), list(t.participants), t.start_at, t.end_at, t.msg_count
    )


async def open_topics(group_id: int, limit: int = 5, *, since: datetime | None = None) -> list[TopicView]:
    """Open topics, most recently active first; none that began before ``since``."""
    query = select(Topic).where(Topic.group_id == group_id, Topic.status == "open")
    if since is not None:
        query = query.where(Topic.start_at >= since)
    async with get_session() as session:
        rows = await session.scalars(query.order_by(Topic.end_at.desc()).limit(limit))
        return [_topic_view(t) for t in rows]


def _entry(g: GlossaryTerm) -> GlossaryEntry:
    return GlossaryEntry(g.id, g.term, list(g.aliases), g.definition, g.confidence, g.locked)


async def glossary_terms(group_id: int) -> list[GlossaryEntry]:
    async with get_session() as session:
        rows = await session.scalars(select(GlossaryTerm).where(GlossaryTerm.group_id == group_id))
        return [_entry(g) for g in rows]


def _contains(column: Any, term: str) -> Any:
    """``column`` contains ``term``, case-insensitively. A Latin-letter term must be a whole word: "CA" does not match
    "Calling". Chinese has no word boundaries, and number slang ("233" for "2333") is written longer, so other terms
    match anywhere."""
    if term.isascii() and any(c.isalpha() for c in term):
        return column.regexp_match(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", flags="i")
    return column.ilike(f"%{term.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')}%")


async def lookup_glossary(group_id: int, term: str, limit: int = 3) -> list[GlossaryEntry]:
    """Exact term/alias match (case-insensitive); else a match inside a term or definition; else nearest vectors."""
    term = term.strip()
    if not term:
        return []
    lowered = term.lower()
    async with get_session() as session:
        scoped = select(GlossaryTerm).where(GlossaryTerm.group_id == group_id)
        exact = (
            await session.scalars(
                scoped.where(
                    or_(
                        func.lower(GlossaryTerm.term) == lowered,
                        text("lower(:t) = ANY(SELECT lower(a) FROM unnest(glossary_terms.aliases) a)").bindparams(
                            t=term
                        ),
                    )
                )
            )
        ).all()
        if exact:
            return [_entry(g) for g in exact]
        fuzzy = (
            await session.scalars(
                scoped.where(or_(_contains(GlossaryTerm.term, term), _contains(GlossaryTerm.definition, term)))
                .order_by(func.length(GlossaryTerm.term))
                .limit(limit)
            )
        ).all()
        if fuzzy:
            return [_entry(g) for g in fuzzy]
    try:
        qv = await _query_vector(term)
    except Exception as e:
        LOGGER.warning("glossary query embedding failed: {!r}", e)
        return []
    if qv is None:
        return []
    space_id, vec = qv
    async with get_session() as session:
        await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        stmt = text(
            "SELECT v.ref_id FROM memory_vectors v WHERE v.group_id = :g AND v.space_id = :s"
            " AND v.kind = 'glossary' AND (v.embedding <=> CAST(:qv AS halfvec)) <= :maxd"
            " ORDER BY v.embedding <=> CAST(:qv AS halfvec) LIMIT :lim"
        ).bindparams(bindparam("qv", type_=HALFVEC(EMBED_DIM)))
        ids = list(
            (
                await session.scalars(
                    stmt,
                    {"g": group_id, "s": space_id, "qv": vec, "maxd": GLOSSARY_MAX_DISTANCE, "lim": limit},
                )
            ).all()
        )
        if not ids:
            return []
        rows = {g.id: g for g in await session.scalars(select(GlossaryTerm).where(GlossaryTerm.id.in_(ids)))}
    return [_entry(rows[i]) for i in ids if i in rows]


async def profiles(group_id: int, user_ids: Sequence[int]) -> dict[int, ProfileView]:
    """Profiles of the given users (missing and opted-out users are absent), each with its ``PROFILE_FACTS``
    highest-ranked active facts (weight with recency decay; archived facts never show)."""
    if not user_ids:
        return {}
    async with get_session() as session:
        rows = (
            await session.scalars(
                select(UserProfile).where(
                    UserProfile.group_id == group_id,
                    UserProfile.user_id.in_(set(user_ids)),
                    UserProfile.opted_out.is_(False),
                )
            )
        ).all()
        if not rows:
            return {}
        half_life = snapshot().settings(group_id).memory.weight_half_life_days
        ranked = (
            select(
                UserProfileFact.user_id,
                UserProfileFact.fact,
                func.row_number()
                .over(
                    partition_by=UserProfileFact.user_id,
                    order_by=(fact_rank(half_life).desc(), UserProfileFact.id.desc()),
                )
                .label("rn"),
            )
            .where(
                UserProfileFact.group_id == group_id,
                UserProfileFact.user_id.in_([p.user_id for p in rows]),
                UserProfileFact.archived_at.is_(None),
            )
            .subquery()
        )
        facts: dict[int, list[str]] = {}
        for uid, fact in (
            await session.execute(
                select(ranked.c.user_id, ranked.c.fact).where(ranked.c.rn <= PROFILE_FACTS).order_by(ranked.c.rn)
            )
        ).all():
            facts.setdefault(uid, []).append(fact)
    return {
        p.user_id: ProfileView(
            p.user_id,
            p.display_name,
            p.summary,
            list(p.interests),
            list(p.traits),
            facts.get(p.user_id, []),
            p.updated_at,
        )
        for p in rows
    }


async def get_profile(group_id: int, user_id: int) -> ProfileView | None:
    """None when the user has no profile or opted out."""
    return (await profiles(group_id, [user_id])).get(user_id)
