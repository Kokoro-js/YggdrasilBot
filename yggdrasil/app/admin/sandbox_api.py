"""Sandbox workspaces (a few per QQ group, one per topic): list them, destroy one or all; background jobs: list,
details and cancel (running ones from Redis, finished ones from the permanent archive)."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, BeforeValidator

from yggdrasil.app.admin import transcripts
from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Ok, Page
from yggdrasil.core.audit import Unavailable, audited_write, not_found
from yggdrasil.core.schema import NEEDS_CONFIRM
from yggdrasil.domain.jobs import archive
from yggdrasil.domain.jobs.model import STATUS_TEXT, Job, JobEvent
from yggdrasil.domain.jobs.runner import runner
from yggdrasil.domain.transcript import store
from yggdrasil.domain.transcript.schema import Entry, TextPart
from yggdrasil.sandbox import WorkspaceManager, manager

_EMPTY_AS_NONE = BeforeValidator(lambda v: v or None)
"""For fields the records keep as "", 0 or {} while there is nothing to say."""

type JobStatusFilter = Literal["running", "succeeded", "failed", "timeout", "cancelled"]
_STATUSES: dict[str, tuple[str, ...]] = {"running": ("starting", "running")}

router = APIRouter(prefix="/sandbox", tags=["sandbox"])


class LinkOut(BaseModel):
    port: int
    url: str
    command: str
    pid: int | None
    created_at: datetime


class WorkspaceOut(BaseModel):
    group_id: int
    name: str
    description: str
    pending: bool  # reserved or reset: no pod yet, created on first use
    claim: Annotated[str | None, _EMPTY_AS_NONE]
    sandbox: str | None
    pod_ip: str
    created_at: datetime
    last_used: datetime
    expires_at: Annotated[datetime | None, _EMPTY_AS_NONE]
    max_until: Annotated[datetime | None, _EMPTY_AS_NONE]
    active: int
    recreate: bool
    links: list[LinkOut]
    jobs: list[str]  # ids of the background jobs running in it


class DestroyedOut(BaseModel):
    destroyed: int


class JobEventOut(BaseModel):
    at: datetime
    text: str


class JobOut(BaseModel):
    id: str
    group_id: int
    workspace: str
    user_id: int
    title: str
    status: str
    created_at: datetime
    deadline: datetime
    ended_at: datetime | None
    error: str
    cancel: str
    report: str


class JobDetail(JobOut):
    spec: str  # the script
    result: str
    report_invocation: Annotated[str | None, _EMPTY_AS_NONE]
    events: list[JobEventOut]  # oldest first


def _ts(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, UTC)


async def _load(job_id: str) -> tuple[Job, list[JobEvent]]:
    """The job with its event log (oldest first): from Redis while it is there, else from the archive."""
    r = runner()
    if (job := await r.get(job_id)) is not None:
        return job, list(reversed(await r.events(job_id)))
    if (archived := await archive.get(job_id)) is not None:
        return archived.job, archived.events
    raise not_found("后台任务")


def _manager() -> WorkspaceManager:
    mgr = manager()
    if not mgr.configured:
        raise Unavailable("工作区未配置（没有设置 YGG_SANDBOX_TOKEN）")
    return mgr


@router.get("/workspaces")
async def list_workspaces() -> Page[WorkspaceOut]:
    """Every group's workspaces, grouped by group (most recently used group first), each group's most recently
    used first."""
    items = await _manager().workspaces()
    latest: dict[int, float] = {}
    for w in items:
        latest[w.group_id] = max(latest.get(w.group_id, 0.0), w.last_used)
    items.sort(key=lambda w: (-latest[w.group_id], w.group_id, -w.last_used))
    out = [WorkspaceOut.model_validate(w, from_attributes=True) for w in items]
    return Page[WorkspaceOut](items=out, total=len(items))


@router.delete("/workspaces/{group_id}/{name}", openapi_extra=NEEDS_CONFIRM)
async def destroy_workspace(group_id: int, name: str, actor: Actor) -> Ok:
    """Destroy one workspace now (its files, links and record), even while an invocation or job is using it."""
    mgr = _manager()
    async with audited_write(actor, "sandbox", "destroy", f"{group_id}/{name}"):
        if not await mgr.destroy(group_id, name, reason=f"admin {actor}"):
            raise not_found("工作区")
    return Ok()


@router.post("/workspaces/destroy-all", openapi_extra=NEEDS_CONFIRM)
async def destroy_all_workspaces(actor: Actor) -> DestroyedOut:
    mgr = _manager()
    async with audited_write(actor, "sandbox", "destroy_all") as c:
        n = await mgr.destroy_all(reason=f"admin {actor}")
        c.detail = {"destroyed": n}
    return DestroyedOut(destroyed=n)


@router.get("/jobs")
async def list_jobs(
    group_id: int | None = None,
    status: JobStatusFilter | None = None,
    q: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[JobOut]:
    """Background jobs of every group, newest first: those still running (or reporting) first, then the archive."""
    statuses = _STATUSES.get(status, (status,)) if status else None
    active = await runner().active()
    live = [
        j
        for j in active
        if (group_id is None or j.group_id == group_id)
        and (statuses is None or j.status in statuses)
        and (not q or archive.matches(j, q))
    ]
    shown = live[offset : offset + limit]
    archived, archived_total = await archive.search(
        group_id=group_id,
        statuses=statuses,
        q=q,
        exclude={j.id for j in active},
        limit=limit - len(shown),
        offset=max(0, offset - len(live)),
    )
    out = [JobOut.model_validate(j, from_attributes=True) for j in [*shown, *archived]]
    return Page[JobOut](items=out, total=len(live) + archived_total)


@router.get("/jobs/{job_id}")
async def get_job(job_id: str) -> JobDetail:
    job, events = await _load(job_id)
    return JobDetail.model_validate({**vars(job), "events": events}, from_attributes=True)


def _text(text: str) -> TextPart:
    return TextPart(text=text, chars=len(text))


def _ending(job: Job) -> list[Entry]:
    if job.running or job.ended_at is None:
        return []
    level = "info" if job.status == "succeeded" else "warn" if job.status == "cancelled" else "error"
    text = STATUS_TEXT.get(job.status, job.status) + (f"：{job.error}" if job.error else "")
    return [Entry(kind="event", at=_ts(job.ended_at), level=level, text=text)]


@router.get("/jobs/{job_id}/transcript")
async def get_job_transcript(job_id: str) -> transcripts.TranscriptOut:
    """The job as a conversation: the script, the bot tools its code called and its output. An archived agent job: what
    the agent did, or its event log when that was not kept yet."""
    job, events = await _load(job_id)
    asked = Entry(kind="user", at=_ts(job.created_at), parts=[_text(job.spec)])
    row = await store.for_job(job_id)
    if job.kind == "agent":
        log = [Entry(kind="event", at=_ts(e.at), level="info", text=e.text) for e in events]
        return await transcripts.build(row, events=_ending(job), fallback=[asked, *log])
    items = [asked, *(Entry.model_validate(e) for e in (row.entries if row is not None else []))]
    if job.ended_at is not None:
        items.append(
            Entry(
                kind="tool",
                at=_ts(job.ended_at),
                call_id="script",
                name="bash",
                outcome="ok" if job.status == "succeeded" else "cancelled" if job.status == "cancelled" else "error",
                duration_ms=int((job.ended_at - job.created_at) * 1000),
                parts=[_text(job.result)] if job.result else [],
            )
        )
    return transcripts.TranscriptOut(
        available=True, source="command", content="full", live=job.running, entries=items + _ending(job)
    )


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, actor: Actor) -> JobOut:
    """Stop a running job; the poller ends it within seconds and the group still gets its report."""
    _manager()
    r = runner()
    if await r.get(job_id) is None:
        raise not_found("后台任务")
    async with audited_write(actor, "sandbox", "cancel_job", job_id):
        job = await r.cancel(job_id, by=f"admin:{actor}")
    if job is None:
        raise not_found("后台任务")
    return JobOut.model_validate(job, from_attributes=True)
