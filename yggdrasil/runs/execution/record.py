"""What a run leaves in the database: its ``Invocation`` row and moderation verdicts, and ``Meta``, the numbers the
row records and the reply's metadata node shows."""

import contextlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import update

from yggdrasil.core.db.models import Invocation, ModerationResult
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.core.schema import META_TITLE
from yggdrasil.domain.moderation.guard import Verdict


@dataclass(slots=True)
class Spend:
    """What a run's tools spent, counted by the tools while the run goes on."""

    calls: Counter[str] = field(default_factory=Counter)  # by tool
    seconds: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))  # wall time by tool
    models: list[tuple[str, int, int]] = field(default_factory=list)  # (model, in, out) of model calls tools made


@dataclass
class Meta:
    models: list[str] = field(default_factory=list)  # provider/model labels, for the invocation record
    model_names: list[str] = field(default_factory=list)  # what the reply shows (no provider)
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    tools: dict[str, int] = field(default_factory=dict)
    tool_seconds: dict[str, float] = field(default_factory=dict)
    slow_tools: frozenset[str] = frozenset()  # tools whose total time is shown
    ack_s: float | None = None
    ttft_s: float | None = None
    tokens_per_s: float | None = None
    total_s: float = 0.0
    moderation: str = ""
    trace_id: str | None = None

    def render(self, fields: list[str]) -> str:
        lines = []
        if "model" in fields and self.model_names:
            lines.append("模型  " + " · ".join(dict.fromkeys(self.model_names)))
        if "tokens" in fields:
            cached = f" / C {self.tokens_cached / 1000:.1f}k" if self.tokens_cached else ""
            lines.append(f"tokens  I {self.tokens_in / 1000:.1f}k / O {self.tokens_out}{cached}")
        if "tools" in fields:
            used = " · ".join(self._tool(k, v) for k, v in sorted(self.tools.items()))
            lines.append("工具  " + (used or "无"))
        if "latency" in fields:
            parts = [f"TTFT {self.ttft_s:.1f}s"] if self.ttft_s is not None else []
            parts.append(f"完成 {self.total_s:.1f}s")
            if self.tokens_per_s is not None:
                parts.append(f"{self.tokens_per_s:.0f} tok/s")
            lines.append("耗时  " + " · ".join(parts))
        if "moderation" in fields and self.moderation:
            lines.append(f"审核  {self.moderation}")
        if "trace" in fields and self.trace_id:
            lines.append(f"trace  {self.trace_id[:16]}")
        return f"{META_TITLE}\n" + "\n".join(lines)

    def _tool(self, name: str, count: int) -> str:
        seconds = self.tool_seconds.get(name)
        took = f" {seconds:.1f}s" if name in self.slow_tools and seconds is not None else ""
        return f"{name}×{count}{took}"


async def start_row(
    *,
    group_id: int | None,
    user_id: int,
    handler: str,
    trigger_message_id: int,
    request_text: str,
    trace_id: str | None,
) -> UUID:
    """Insert the run's ``Invocation`` row (status ``running``); returns its id."""
    async with get_session() as session:
        row = Invocation(
            group_id=group_id,
            user_id=user_id,
            handler=handler,
            trigger_qq_message_id=trigger_message_id,
            request_text=request_text[:2000],
            status="running",
            trace_id=trace_id,
        )
        session.add(row)
        await session.flush()
        return row.id


async def limited_row(
    *, group_id: int | None, user_id: int, handler: str, trigger_message_id: int, request_text: str, why: str
) -> None:
    """The row of a request the limits refused, for which no run starts. Never raises."""
    try:
        async with get_session() as session:
            session.add(
                Invocation(
                    group_id=group_id,
                    user_id=user_id,
                    handler=handler,
                    trigger_qq_message_id=trigger_message_id,
                    request_text=request_text[:2000],
                    status="ratelimited",
                    error=why,
                )
            )
    except Exception:
        LOGGER.exception("failed to record a rate limited request of user {} in group {}", user_id, group_id)


async def save_verdict(invocation_id: UUID, v: Verdict) -> None:
    async with get_session() as session:
        session.add(
            ModerationResult(
                invocation_id=invocation_id,
                stage=v.stage,
                verdict=v.verdict,
                score=v.score,
                categories=v.categories,
                action=v.action,
                model=v.model,
                latency_ms=v.latency_ms,
            )
        )


async def finish_row(
    invocation_id: UUID, status: str, error: str | None, meta: Meta, ack_kind: str | None, **extra: object
) -> None:
    """Record the run's outcome and numbers on its row; logs failures rather than dropping them silently."""
    try:
        async with get_session() as session:
            await session.execute(
                update(Invocation)
                .where(Invocation.id == invocation_id)
                .values(
                    status=status,
                    error=error,
                    models=list(dict.fromkeys(meta.models)),
                    tokens_in=meta.tokens_in,
                    tokens_out=meta.tokens_out,
                    tokens_cached=meta.tokens_cached,
                    tool_calls=meta.tools,
                    ack_kind=ack_kind,
                    ack_latency_ms=int(meta.ack_s * 1000) if meta.ack_s is not None else None,
                    duration_ms=int(meta.total_s * 1000),
                    **extra,
                )
            )
    except Exception:
        LOGGER.exception("failed to finish invocation row {} (status={})", invocation_id, status)


async def progress_row(invocation_id: UUID, meta: Meta) -> None:
    """What a run still going has spent so far, on its row; never touches a row that has its outcome."""
    with contextlib.suppress(Exception):
        async with get_session() as session:
            await session.execute(
                update(Invocation)
                .where(Invocation.id == invocation_id, Invocation.status == "running")
                .values(
                    models=list(dict.fromkeys(meta.models)),
                    tokens_in=meta.tokens_in,
                    tokens_out=meta.tokens_out,
                    tokens_cached=meta.tokens_cached,
                    tool_calls=meta.tools,
                )
            )


async def fail_stale_running(*, older_than: timedelta = timedelta(minutes=30)) -> int:
    """Mark orphaned ``running`` rows left behind by a killed process as ``failed`` (M3)."""
    cutoff = datetime.now(UTC) - older_than
    async with get_session() as session:
        result = await session.execute(
            update(Invocation)
            .where(Invocation.status == "running", Invocation.created_at < cutoff)
            .values(status="failed", error="进程异常退出，运行中断")
        )
        return int(result.rowcount or 0)  # pyright: ignore[reportAttributeAccessIssue]
