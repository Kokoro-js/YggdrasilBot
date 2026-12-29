from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import ARRAY, Float, ForeignKey, Identity, Index, LargeBinary, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column

from yggdrasil.core.db.base import Base


class Invocation(Base):
    """One triggered bot run, from match to delivery. Linked to its trace."""

    __tablename__ = "invocations"
    __table_args__ = (
        Index("ix_invocations_created", "created_at"),
        Index("ix_invocations_group_created", "group_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    group_id: Mapped[int | None]
    user_id: Mapped[int]
    handler: Mapped[str] = mapped_column(Text)
    trigger_qq_message_id: Mapped[int | None]
    # The bot message that answered (forward, or the reviewed text): who asked for a bot message,
    # e.g. to let the asker recall it. QQ ids repeat, so only look up recent rows.
    reply_qq_message_id: Mapped[int | None]
    request_text: Mapped[str] = mapped_column(Text, default="")
    # running | ok | done | silent | blocked_input | review | rejected | dropped | failed | ratelimited | cancelled
    # (ops runs: done | reply | handoff until 2026-11); the console filters by groups of them
    # (app.admin.invocations)
    status: Mapped[str] = mapped_column(Text, default="running")
    models: Mapped[list[Any]] = mapped_column(default=list)
    tokens_in: Mapped[int] = mapped_column(default=0)
    tokens_out: Mapped[int] = mapped_column(default=0)
    tokens_cached: Mapped[int] = mapped_column(default=0)
    tool_calls: Mapped[dict[str, Any]] = mapped_column(default=dict)  # {tool: count}
    ack_kind: Mapped[str | None] = mapped_column(Text)
    ack_latency_ms: Mapped[int | None]
    duration_ms: Mapped[int | None]
    input_verdict: Mapped[dict[str, Any] | None]
    output_verdict: Mapped[dict[str, Any] | None]
    reply: Mapped[dict[str, Any] | None]
    trace_id: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)


class InvocationSession(Base):
    """The agent run of a delivered answer, kept a short while so a reply to that answer continues it
    (``pipeline.session``): how the agent was built (route, instructions, tool names, workspace suite, skills), the
    pydantic-ai messages exactly as sent, the run's handles, its block nonce and the newest chat message it had seen."""

    __tablename__ = "invocation_sessions"
    __table_args__ = (Index("ix_invocation_sessions_created", "created_at"),)

    invocation_id: Mapped[UUID] = mapped_column(ForeignKey("invocations.id", ondelete="CASCADE"), primary_key=True)
    handler: Mapped[str] = mapped_column(Text)
    instructions: Mapped[str] = mapped_column(Text)
    tools: Mapped[list[Any]]
    sandbox: Mapped[bool]
    skills: Mapped[list[Any]] = mapped_column(default=list, server_default="[]")  # agent.skills names
    messages: Mapped[list[Any]]
    handles: Mapped[dict[str, Any]]
    nonce: Mapped[str] = mapped_column(Text)
    seen_message_id: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class ModerationResult(Base):
    __tablename__ = "moderation_results"
    __table_args__ = (Index("ix_moderation_results_created", "created_at"),)

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="CASCADE"))
    stage: Mapped[str] = mapped_column(Text)  # input | ack | output
    verdict: Mapped[str] = mapped_column(Text)  # Safe | Controversial | Unsafe
    score: Mapped[float] = mapped_column(Float)
    categories: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    action: Mapped[str] = mapped_column(Text)  # pass | review | drop
    model: Mapped[str] = mapped_column(Text, default="")
    latency_ms: Mapped[int] = mapped_column(default=0)


class ReviewItem(Base):
    __tablename__ = "review_items"
    __table_args__ = (Index("ix_review_items_status", "status", "expires_at"),)

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)  # shown as R<id>
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="SET NULL"))
    group_id: Mapped[int]
    user_id: Mapped[int]
    trigger_qq_message_id: Mapped[int | None]
    request_text: Mapped[str] = mapped_column(Text, default="")
    reply: Mapped[dict[str, Any]]  # serialized BotReply
    verdict: Mapped[dict[str, Any]]
    status: Mapped[str] = mapped_column(Text, default="pending")  # pending | sending | approved | rejected | expired
    decided_by: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None]
    expires_at: Mapped[datetime]


class Feedback(Base):
    """What a member told the bot about the bot itself, written down by the model (``agent.tools.feedback``) for
    whoever maintains it. Shown as F<id>."""

    __tablename__ = "feedback"
    __table_args__ = (Index("ix_feedback_status_created", "status", text("created_at DESC")),)

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    group_id: Mapped[int | None]  # None: said in a private chat
    user_id: Mapped[int]
    invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="SET NULL"))  # the run
    # The bot message the member was replying to (``invocations.reply_qq_message_id`` of the answer it is about).
    about_qq_message_id: Mapped[int | None]
    kind: Mapped[str] = mapped_column(Text)  # bug | answer | wish | praise | other
    summary: Mapped[str] = mapped_column(Text)
    quote: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(Text, default="open")  # unverified | open | done | invalid
    note: Mapped[str] = mapped_column(Text, default="")
    handled_by: Mapped[str | None] = mapped_column(Text)
    handled_at: Mapped[datetime | None]


class ScheduledTask(Base):
    """One-shot scheduled reminder or delayed AI follow-up (``yggdrasil.schedule``). Shown as T<id>."""

    __tablename__ = "scheduled_tasks"
    __table_args__ = (
        Index("ix_scheduled_tasks_pending_due", "next_attempt_at", postgresql_where=text("status = 'pending'")),
        Index(
            "ix_scheduled_tasks_active_scope",
            "group_id",
            "user_id",
            postgresql_where=text("status IN ('pending', 'running')"),
        ),
        Index("ix_scheduled_tasks_running_claimed", "claimed_at", postgresql_where=text("status = 'running'")),
        Index("ix_scheduled_tasks_created", text("created_at DESC")),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)  # shown as T<id>
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    group_id: Mapped[int | None]  # None: superuser private chat
    user_id: Mapped[int]
    trigger_qq_message_id: Mapped[int | None]
    mode: Mapped[str] = mapped_column(Text)  # remind | followup
    title: Mapped[str] = mapped_column(Text)
    prompt: Mapped[str] = mapped_column(Text, default="")
    fire_at: Mapped[datetime]
    next_attempt_at: Mapped[datetime]
    attempts: Mapped[int] = mapped_column(default=0)
    # pending | running | done | cancelled | expired | failed
    status: Mapped[str] = mapped_column(Text, default="pending")
    created_invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="SET NULL"))
    fired_invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="SET NULL"))
    claimed_at: Mapped[datetime | None]
    fired_at: Mapped[datetime | None]
    cancelled_at: Mapped[datetime | None]
    cancelled_by: Mapped[str | None] = mapped_column(Text)  # qq:<uid> | system
    error: Mapped[str | None] = mapped_column(Text)


class BotEvent(Base):
    """A non-message QQ event worth keeping: requests (with their decision) and notices about
    the bot itself or members of enabled groups. Shown as E<id>."""

    __tablename__ = "bot_events"
    __table_args__ = (
        Index("ix_bot_events_at", "at"),
        Index("ix_bot_events_status", "status", "at"),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    at: Mapped[datetime] = mapped_column(server_default=func.now())
    # request.group.invite | request.group.add | request.friend | notice.group_decrease.kick_me | ...
    kind: Mapped[str] = mapped_column(Text)
    group_id: Mapped[int | None]
    user_id: Mapped[int | None]  # who it is about (requester, member, the bot)
    operator_id: Mapped[int | None]  # who did it (inviter, admin who kicked or banned)
    data: Mapped[dict[str, Any]] = mapped_column(default=dict)  # raw event (requests keep their flag here)
    # requests only: pending | approved | rejected | expired | failed
    status: Mapped[str | None] = mapped_column(Text)
    handled_by: Mapped[str | None] = mapped_column(Text)  # qq:<id> | email | auto
    handled_at: Mapped[datetime | None]


class SandboxJob(Base):
    """A finished background job (``yggdrasil.domain.jobs.runner``), kept for good: running jobs live in Redis and are
    archived here once their report is settled. ``record`` is the job's Redis hash (``Job.to_hash``), ``events`` its
    event log oldest first (``[{"at": epoch, "text": ...}]``)."""

    __tablename__ = "sandbox_jobs"
    __table_args__ = (
        Index("ix_sandbox_jobs_created", text("created_at DESC")),
        Index("ix_sandbox_jobs_group_created", "group_id", text("created_at DESC")),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    group_id: Mapped[int]
    user_id: Mapped[int]
    kind: Mapped[str] = mapped_column(Text)  # command | agent (until 2026-12)
    workspace: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)  # succeeded | failed | timeout | cancelled
    created_at: Mapped[datetime]
    ended_at: Mapped[datetime | None]
    record: Mapped[dict[str, Any]]
    events: Mapped[list[Any]]
    archived_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Transcript(Base):
    """The whole conversation of one agent run, for the console (``yggdrasil.domain.transcript``): an invocation's
    pydantic-ai run, or the bot tools a background job's code called.

    ``entries`` is the normalized conversation (``transcript.schema.Entry`` dicts, oldest first); ``context`` holds
    what the entries point at: QQ message snapshots by id, group cards by QQ number. ``content`` is ``full`` or
    ``metadata`` (``privacy.capture_llm_content`` off: no text, arguments or images)."""

    __tablename__ = "transcripts"

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    invocation_id: Mapped[UUID | None] = mapped_column(ForeignKey("invocations.id", ondelete="CASCADE"), unique=True)
    job_id: Mapped[str | None] = mapped_column(Text, unique=True)
    source: Mapped[str] = mapped_column(Text)  # pydantic-ai | command | omp (agent jobs, until 2026-12)
    content: Mapped[str] = mapped_column(Text)  # full | metadata
    entries: Mapped[list[Any]] = mapped_column(default=list)
    context: Mapped[dict[str, Any]] = mapped_column(default=dict)
    size_bytes: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())


class TranscriptBlob(Base):
    """An image a transcript shows (prompt images, tool results, renders), stored once, under the hash of the bytes the
    run had: a PNG is kept as WebP (``transcript.store.smaller``), so ``data`` need not hash to ``sha256``. Stickers
    are not here: ``sticker_blobs`` has them (``transcript.store.blob`` looks in both)."""

    __tablename__ = "transcript_blobs"

    sha256: Mapped[str] = mapped_column(Text, primary_key=True)
    mime: Mapped[str] = mapped_column(Text)
    size: Mapped[int]
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
