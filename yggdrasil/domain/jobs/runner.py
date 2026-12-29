"""Background jobs in group workspaces: long shell commands that outlive the invocation that started them.

Everything lives in files and Redis, nothing in long-lived connections, so a restarted bot carries on:

- the job's process runs detached in the workspace under ``/opt/ygg/ygg sh start``, writing into
  ``/workspace/.ygg/jobs/<id>/`` and, when it ends, an ``exit`` file;
- ``ygg:sandbox:job:<id>`` (a hash) holds the record, ``ygg:sandbox:jobs:running:<gid>`` the group's running
  jobs (the concurrency limit), ``ygg:sandbox:jobs:group:<gid>`` the group's history and
  ``ygg:sandbox:jobs:active`` every job the poller still has to look at (running, or its report pending);
- the poller (``JobRunner``, in the bot process) visits active jobs every few seconds under a per-job Redis
  lock (safe with more than one bot replica, e.g. during a rolling update): it renews the workspace, looks for the
  exit file over sandboxd, enforces deadlines and cancellation, and when a job ends starts a synthetic chat
  invocation that reports the result back to the requester.

While a job runs its supervisor pid sits in its workspace's keep hash (``job:<id>``), so the end-of-invocation
reap spares it and the workspace is never evicted; starting a job pushes the workspace's hard cap out so the
job fits. A workspace that is destroyed or replaced meanwhile fails the job on its next poll.

This module is the poller; the record and its Redis keys are in ``model``, the in-workspace commands in
``ops``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.workspaces import WorkspaceError

from yggdrasil.core.inflight import track
from yggdrasil.core.kv import redis_client
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.jobs.archive import archive_job
from yggdrasil.domain.jobs.model import (
    ACTIVE_KEY,
    LOCK_PREFIX,
    RETENTION_S,
    STATUS_TEXT,
    TERMINAL,
    Job,
    JobEvent,
    JobStatus,
    ReportDeferred,
    Requester,
    events_key,
    fmt_duration,
    group_key,
    keep_field,
    running_key,
)
from yggdrasil.domain.jobs.ops import JobOps
from yggdrasil.sandbox import grants
from yggdrasil.sandbox.backend import SandboxdWorkspace
from yggdrasil.sandbox.errors import SandboxError
from yggdrasil.sandbox.manager import WorkspaceManager, manager
from yggdrasil.sandbox.state import JOB_KEY_PREFIX, job_key, keep_key, random_id

if TYPE_CHECKING:
    from redis.asyncio import Redis

    from yggdrasil.core.settings import Settings, ToolSettings

POLL_S = 3.0
LOCK_TTL = 120
"""Seconds a poller holds a job; longer than any single visit (helper commands time out well before)."""
START_GRACE_S = 120.0
"""A job still ``starting`` after this long was abandoned mid-start (bot restarted): it is failed."""
START_MARGIN_S = 180.0
"""Extra room a new job needs before the workspace's max age, on top of its run time (stopping it, polling)."""
REPORT_RETRY_S = 30.0
REPORT_GIVE_UP_S = 3600.0
"""A report that could not even start (no bot connection, queue full) for this long is dropped."""
REPORT_STALE_S = 1200.0
"""A report marked running this long ago died with its bot process; it is retried."""
REPORT_ATTEMPTS = 3
EVENTS_KEEP = 1000  # the whole log of any realistic job; it is archived in full when the job settles
HEAD_CHARS = 2000
TAIL_CHARS = 6000

_GONE = "工作区已被回收或重置，任务中断，里面的文件都没了。"

# Reserve a running slot and create the record: 0 ok, 1 group at its limit.
_RESERVE = """
for _, id in ipairs(redis.call('HKEYS', KEYS[1])) do
  if redis.call('EXISTS', ARGV[4] .. id) == 0 then redis.call('HDEL', KEYS[1], id) end
end
if redis.call('HLEN', KEYS[1]) >= tonumber(ARGV[1]) then return 1 end
redis.call('HSET', KEYS[1], ARGV[2], 1)
redis.call('HSET', KEYS[2], unpack(ARGV, 5))
redis.call('ZADD', KEYS[3], ARGV[3], ARGV[2])
redis.call('SADD', KEYS[4], ARGV[2])
return 0
"""
# Set fields of a job record only while its status is still ARGV[1]: 1 = done, 0 = the status moved on.
_CAS_STATUS = (
    "if redis.call('HGET', KEYS[1], 'status') ~= ARGV[1] then return 0 end "
    "redis.call('HSET', KEYS[1], unpack(ARGV, 2)) return 1"
)


Reporter = Callable[[Job], Awaitable[str | None]]
"""Runs the report invocation of a finished job; returns its invocation id."""
Archiver = Callable[[Job, list[JobEvent]], Awaitable[None]]
"""Stores a settled job for good with its event log (oldest first)."""


class JobRunner:
    """Starts, lists, cancels and polls background jobs. One per process (``runner()``)."""

    def __init__(
        self,
        *,
        workspaces: Callable[[], WorkspaceManager] = manager,
        redis: Callable[[], Redis] = redis_client,
        ops: Callable[[SandboxdWorkspace, str], JobOps] = JobOps,
        report: Reporter | None = None,
        archive: Archiver = archive_job,
        settings: Callable[[int], Settings] = lambda group_id: snapshot().settings(group_id),
        poll_s: float = POLL_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.report = report  # belongs to an upper layer: the bot process sets it at startup
        self._workspaces = workspaces
        self._r = redis
        self._ops = ops
        self._archive = archive
        self._settings = settings
        self._poll_s = poll_s
        self._clock = clock
        self._wake = asyncio.Event()
        self._inflight: dict[str, asyncio.Task[None]] = {}

    # --- records --------------------------------------------------------------------------------------

    async def get(self, job_id: str) -> Job | None:
        data = cast(dict[str, str], await self._r().hgetall(job_key(job_id)))  # pyright: ignore[reportGeneralTypeIssues]
        return Job.from_hash(data) if data else None

    async def _save(self, job: Job, *fields: str) -> None:
        data = job.to_hash()
        await self._r().hset(job_key(job.id), mapping={k: data[k] for k in fields})  # pyright: ignore[reportGeneralTypeIssues]

    async def for_group(self, group_id: int, *, limit: int = 10) -> list[Job]:
        """The group's jobs, newest first (running and recently finished)."""
        r = self._r()
        await r.zremrangebyscore(group_key(group_id), 0, self._clock() - RETENTION_S)
        ids = cast(list[str], await r.zrevrange(group_key(group_id), 0, limit - 1))
        jobs = [j for j in [await self.get(i) for i in ids] if j is not None]
        return jobs

    async def active(self) -> list[Job]:
        """Jobs not yet archived (running, or finished with the report still pending), newest first."""
        ids = cast(set[str], await self._r().smembers(ACTIVE_KEY))  # pyright: ignore[reportGeneralTypeIssues]
        jobs = [j for j in [await self.get(i) for i in ids] if j is not None]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    async def events(self, job_id: str, *, limit: int = EVENTS_KEEP) -> list[JobEvent]:
        raw = cast(list[str], await self._r().lrange(events_key(job_id), 0, limit - 1))
        out: list[JobEvent] = []
        for item in raw:
            at, _, text = item.partition("\t")
            try:
                out.append(JobEvent(at=float(at), text=text))
            except ValueError:
                continue
        return out

    async def _event(self, job: Job, text: str) -> None:
        r = self._r()
        await r.lpush(events_key(job.id), f"{self._clock()!r}\t{text[:300]}")  # pyright: ignore[reportGeneralTypeIssues]
        await r.ltrim(events_key(job.id), 0, EVENTS_KEEP - 1)  # pyright: ignore[reportGeneralTypeIssues]

    # --- starting -------------------------------------------------------------------------------------

    async def _admit(self, req: Requester, backend: Any, workspace: str, cfg: ToolSettings) -> tuple[str, float]:
        """Attach the workspace, check what does not need the reservation and push the workspace's hard cap out
        so the job fits: (claim, seconds allowed)."""
        if cfg.sandbox_max_jobs <= 0:
            raise SandboxError("后台任务已关闭")
        await backend.working_dir()
        ref = backend.ref
        if ref is None:
            raise SandboxError("工作区不可用")
        limit_s = cfg.sandbox_job_command_min * 60
        # A later invocation retires a workspace with less than sandbox_invocation_s left before its cap (the
        # manager's max-age rule), which would end the job: the cap must lie past the job's deadline by that much,
        # plus time to stop it.
        until = self._clock() + limit_s + cfg.sandbox_invocation_s + START_MARGIN_S
        if await self._workspaces().extend(req.group_id, workspace, ref.id, until, cfg) is None:
            raise SandboxError("工作区刚被重置或回收，稍后再试")
        return ref.id, float(limit_s)

    async def _reserve(self, job: Job, cfg: ToolSettings) -> None:
        data = job.to_hash()
        flat: list[str] = [x for kv in data.items() for x in kv]
        code = int(
            cast(
                int,
                await self._r().eval(  # pyright: ignore[reportGeneralTypeIssues]
                    _RESERVE,
                    4,
                    running_key(job.group_id),
                    job_key(job.id),
                    group_key(job.group_id),
                    ACTIVE_KEY,
                    str(cfg.sandbox_max_jobs),
                    job.id,
                    repr(job.created_at),
                    JOB_KEY_PREFIX,
                    *flat,
                ),
            )
        )
        if code == 1:
            raise SandboxError(f"本群同时最多 {cfg.sandbox_max_jobs} 个后台任务，先等一个结束或用 cancel_job 取消")

    async def _cas(self, job_id: str, expect: str, **values: str) -> bool:
        """Set ``values`` on the job record only while its status is still ``expect``."""
        flat = [x for kv in values.items() for x in kv]
        done = await self._r().eval(_CAS_STATUS, 1, job_key(job_id), expect, *flat)  # pyright: ignore[reportGeneralTypeIssues]
        return int(cast(int, done)) == 1

    async def _abort_start(self, job: Job, ops: JobOps, error: str, *, kill: bool) -> None:
        """Undo a start that failed, was cancelled, took too long or has an unknown outcome: stop whatever may
        have started (the supervisor writes ``<dir>/pid`` before it answers), revoke the bridge token and, unless
        the poller already failed the job, release its slot. Never raises."""
        if kill:
            try:
                await ops.kill()
            except Exception:
                LOGGER.opt(exception=True).info("stopping half-started sandbox job {} failed", job.id)
        r = self._r()
        try:
            await r.hdel(keep_key(job.group_id, job.workspace), keep_field(job.id))  # pyright: ignore[reportGeneralTypeIssues]
            await grants.revoke_token(job.id)
            now = self._clock()
            if await self._cas(
                job.id, "starting", status="failed", error=error[:2000], ended_at=repr(now), report="skipped"
            ):
                job.status, job.error, job.ended_at, job.report = "failed", error[:2000], now, "skipped"
                await r.hdel(running_key(job.group_id), job.id)  # pyright: ignore[reportGeneralTypeIssues]
                await self._settle(job)
        except Exception:
            LOGGER.exception("cleaning up the failed start of sandbox job {} failed", job.id)

    def _new(self, req: Requester, workspace: str, claim: str, title: str, script: str, limit_s: float) -> Job:
        now = self._clock()
        return Job(
            id=random_id(8),
            group_id=req.group_id,
            user_id=req.user_id,
            trigger_message_id=req.trigger_message_id,
            invocation_id=req.invocation_id,
            request_text=req.request_text[:2000],
            title=" ".join(title.split())[:40] or "后台命令",
            spec=script,
            workspace=workspace,
            claim=claim,
            created_at=now,
            deadline=now + limit_s,
            renewed_at=now,
            handles=req.handles,
        )

    async def _started(self, job: Job, pid: int, ops: JobOps) -> None:
        """Mark the job running, unless the poller has meanwhile given up on it (``START_GRACE_S``): then the
        process just started is stopped again and the start fails."""
        r = self._r()
        # The keep entry first: the moment the record says running, the reap must already spare the process.
        await r.hset(keep_key(job.group_id, job.workspace), keep_field(job.id), str(pid))  # pyright: ignore[reportGeneralTypeIssues]
        if not await self._cas(job.id, "starting", status="running", pid=str(pid)):
            await asyncio.shield(self._abort_start(job, ops, "启动太慢", kill=True))
            raise SandboxError("后台任务启动太慢，已被判定失败，刚启动的进程也已停掉；可以重试")
        job.pid, job.status = pid, "running"
        await self._event(job, "已启动")
        self._wake.set()

    async def start(self, req: Requester, backend: Any, *, workspace: str, script: str, title: str) -> Job:
        """Start ``script`` detached in the group's workspace ``workspace`` (``backend``: the invocation's session
        backend, attached to it). With the tool bridge served, ``<job dir>/bridge.json`` carries the job's token,
        which the helper hands to the script as ``YGG_BRIDGE_URL`` / ``YGG_BRIDGE_TOKEN``: it calls the requesting
        run's tools, as the requester. What a failed start left behind is cleaned up."""
        cfg = self._settings(req.group_id).tools
        claim, limit_s = await self._admit(req, backend, workspace, cfg)
        job = self._new(req, workspace, claim, title, script, limit_s)
        await self._reserve(job, cfg)
        ops = self._ops(backend, job.dir)
        sent = False
        try:
            url = grants.bridge_url()
            if url is not None and cfg.bridge_job_limit > 0:
                scope = grants.ToolScope(req.tools, req.user_id, req.invocation_id, cfg.bridge_job_limit)
                token = await grants.issue_token(
                    group_id=req.group_id, job_id=job.id, ttl_s=int(limit_s) + 600, scope=scope
                )
                await ops.write(f"{job.dir}/bridge.json", json.dumps({"url": url, "token": token}).encode())
            await ops.write(f"{job.dir}/script.sh", script.encode())
            sent = True
            pid = await ops.start()
        except BaseException as e:
            await asyncio.shield(self._abort_start(job, ops, f"启动失败：{e}", kill=sent))
            if not isinstance(e, Exception):
                raise
            raise SandboxError(f"后台任务没能启动（{e}）；可能已启动的部分已经停掉，这个任务不会再回报") from e
        await self._started(job, pid, ops)
        LOGGER.bind(audit="sandbox", action="job_start", group=job.group_id, job=job.id).info(
            "sandbox job {} started in group {} pid={}", job.id, job.group_id, pid
        )
        return job

    # --- cancelling -----------------------------------------------------------------------------------

    async def cancel(self, job_id: str, *, by: str, group_id: int | None = None) -> Job | None:
        """Ask the poller to stop a running job (it does so within a poll interval). ``group_id`` restricts
        the lookup to one group; returns the job, or ``None`` when there is no such job."""
        job = await self.get(job_id)
        if job is None or (group_id is not None and job.group_id != group_id):
            return None
        if job.running and not job.cancel:
            await self._r().hset(job_key(job_id), "cancel", by)  # pyright: ignore[reportGeneralTypeIssues]
            job.cancel = by
            await self._event(job, f"请求取消（{by.split(':', 1)[0]}）")
            self._wake.set()
        return job

    async def wait_finished(self, job_id: str, *, within: float) -> Job | None:
        """Poll the record until the job is no longer running (or ``within`` seconds pass)."""
        deadline = time.monotonic() + within
        while True:
            job = await self.get(job_id)
            if job is None or not job.running or time.monotonic() >= deadline:
                return job
            await asyncio.sleep(0.5)

    # --- polling --------------------------------------------------------------------------------------

    async def run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                LOGGER.exception("sandbox job poll failed")
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), self._poll_s)
            except TimeoutError:
                pass

    async def tick(self, *, wait: bool = False) -> None:
        """Visit every active job not already being visited by this process; ``wait`` (tests) awaits them."""
        ids = cast(set[str], await self._r().smembers(ACTIVE_KEY))  # pyright: ignore[reportGeneralTypeIssues]
        for job_id in sorted(ids):
            task = self._inflight.get(job_id)
            if task is not None and not task.done():
                continue
            task = asyncio.create_task(self._visit(job_id), name=f"sandbox-job-{job_id}")
            self._inflight[job_id] = task
            task.add_done_callback(lambda t, i=job_id: self._inflight.get(i) is t and self._inflight.pop(i))
        if wait:
            pending = [t for t in self._inflight.values() if not t.done()]
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def aclose(self) -> None:
        """Stop in-flight visits (shutdown); the jobs themselves keep running and are resumed later."""
        tasks = [t for t in self._inflight.values() if not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _visit(self, job_id: str) -> None:
        lock = self._r().lock(f"{LOCK_PREFIX}{job_id}", timeout=LOCK_TTL, blocking=False)
        if not await lock.acquire():
            return  # another replica (or a stale lock) has it
        report: Job | None = None
        try:
            job = await self.get(job_id)
            if job is None:
                await self._r().srem(ACTIVE_KEY, job_id)  # pyright: ignore[reportGeneralTypeIssues]
                return
            if job.status == "starting":
                # Only while still starting: a start finishing right now wins, and this visit leaves it alone.
                if self._clock() - job.created_at > START_GRACE_S and await self._cas(
                    job.id, "starting", status="failed"
                ):
                    await self._finish(job, "failed", error="启动过程中断（bot 重启或启动太慢）")
            elif job.status == "running":
                await self._step(job)
            if job.status in TERMINAL:
                report = await self._claim_report(job)
        except Exception:
            LOGGER.exception("sandbox job {} poll failed", job_id)
        finally:
            try:
                await asyncio.shield(lock.release())
            except Exception:
                LOGGER.exception("releasing job lock {} failed", job_id)
        if report is not None:
            # Tracked like an event-triggered reply, so a rolling update's drain waits for it; shielded so the
            # poller's own cancellation at shutdown does not cut a reply half sent.
            await asyncio.shield(track(self._run_report(report)))

    async def _step(self, job: Job) -> None:
        found = await self._workspaces().backend_for(job.group_id, job.workspace)
        if found is None or found[1] != job.claim:
            if found is not None:
                await found[0].aclose()
            await self._finish(job, "failed", error=_GONE)
            return
        backend = found[0]
        try:
            ops = self._ops(backend, job.dir)
            if job.cancel:
                await self._stop(job, ops, "cancelled")
                return
            if self._clock() >= job.deadline:
                await self._stop(job, ops, "timeout")
                return
            await self._renew(job)
            await self._look(job, ops)
        except WorkspaceError as e:
            # Unreachable or gone: a gone sandbox shows up as "claim changed / no workspace" on a later poll,
            # a restarting one recovers; the deadline bounds both.
            LOGGER.warning("sandbox job {} poll: workspace error {}", job.id, e)
        finally:
            await backend.aclose()

    async def _renew(self, job: Job) -> None:
        cfg = self._settings(job.group_id).tools
        if self._clock() - job.renewed_at < cfg.sandbox_idle_min * 60 / 4:
            return
        job.renewed_at = self._clock()
        await self._save(job, "renewed_at")
        if not await self._workspaces().renew(job.group_id, job.workspace, cfg):
            LOGGER.warning("sandbox job {}: renewing the workspace failed", job.id)

    async def _look(self, job: Job, ops: JobOps) -> None:
        """Finish the job if its process has ended."""
        poll = await ops.poll()
        if poll.gone:
            await self._finish(job, "failed", error=_GONE)
            return
        if poll.exit is None:
            return
        out = await ops.output(f"{job.dir}/out", head=HEAD_CHARS, tail=TAIL_CHARS)
        code, sig = poll.exit.exit, poll.exit.signal
        job.exit_code = code
        how = f"退出码 {code}" if code is not None else f"被信号 {sig} 终止"
        result = f"{how}，输出 {out.size} 字节（完整输出在 {job.dir}/out）\n{out.text}".rstrip()
        await self._finish(job, "succeeded" if code == 0 else "failed", result=result)

    async def _stop(self, job: Job, ops: JobOps, status: JobStatus) -> None:
        result = ""
        try:
            await ops.kill()
        except Exception:
            LOGGER.exception("killing sandbox job {} failed", job.id)
        try:
            out = await ops.output(f"{job.dir}/out", head=HEAD_CHARS, tail=TAIL_CHARS)
            result = f"输出 {out.size} 字节（完整输出在 {job.dir}/out）\n{out.text}".rstrip()
        except Exception:
            LOGGER.exception("reading the output of sandbox job {} failed", job.id)
        over = f"超过最长运行时间（{fmt_duration(job.deadline - job.created_at)}），已停止"
        await self._finish(job, status, result=result, error=over if status == "timeout" else "已按要求取消")

    async def _finish(self, job: Job, status: JobStatus, *, result: str = "", error: str = "") -> None:
        """Record the outcome and release what the running job held (keep entry, slot, bridge token). Leftover
        processes are left to the next end-of-invocation reap, which spares the services behind public links."""
        job.status, job.ended_at = status, self._clock()
        job.result, job.error = result[:20000], error[:2000]
        try:
            await grants.revoke_token(job.id)
        except Exception:
            LOGGER.exception("revoking the bridge token of sandbox job {} failed", job.id)
        job.report = "skipped" if job.cancel.startswith("chat:") else "pending"
        job.report_at = self._clock()
        r = self._r()
        await r.hdel(keep_key(job.group_id, job.workspace), keep_field(job.id))  # pyright: ignore[reportGeneralTypeIssues]
        await r.hdel(running_key(job.group_id), job.id)  # pyright: ignore[reportGeneralTypeIssues]
        await self._save(job, "status", "ended_at", "result", "error", "exit_code", "report", "report_at")
        await self._event(job, f"{STATUS_TEXT[status]}" + (f"：{error[:100]}" if error else ""))
        LOGGER.bind(audit="sandbox", action="job_end", group=job.group_id, job=job.id).info(
            "sandbox job {} ended: {} {}", job.id, status, error[:200]
        )

    # --- reporting ------------------------------------------------------------------------------------

    async def _claim_report(self, job: Job) -> Job | None:
        """Under the job lock: decide whether this visit runs the report; marks it running when so."""
        now = self._clock()
        if job.report == "running" and now - job.report_at > REPORT_STALE_S:
            job.report, job.report_attempts = "pending", job.report_attempts + 1
            await self._save(job, "report", "report_attempts")
        if job.report == "pending" and job.report_attempts >= REPORT_ATTEMPTS:
            job.report = "failed"
            await self._save(job, "report")
        if job.report in ("done", "skipped", "failed", ""):
            await self._settle(job)
            return None
        if job.report != "pending" or now < job.report_at:
            return None
        job.report, job.report_at = "running", now
        await self._save(job, "report", "report_at")
        return job

    async def _run_report(self, job: Job) -> None:
        try:
            if self.report is None:
                raise ReportDeferred("no reporter set")
            invocation = await self.report(job)
        except ReportDeferred as e:
            now = self._clock()
            if job.ended_at is not None and now - job.ended_at > REPORT_GIVE_UP_S:
                LOGGER.warning("sandbox job {}: giving up on its report ({})", job.id, e)
                job.report = "failed"
                await self._save(job, "report")
            else:
                job.report, job.report_at = "pending", now + REPORT_RETRY_S
                await self._save(job, "report", "report_at")
            return
        except Exception:
            LOGGER.exception("report of sandbox job {} failed", job.id)
            job.report, job.report_attempts = "pending", job.report_attempts + 1
            job.report_at = self._clock() + REPORT_RETRY_S
            await self._save(job, "report", "report_attempts", "report_at")
            return
        job.report, job.report_invocation = "done", invocation or ""
        await self._save(job, "report", "report_invocation")
        await self._settle(job)

    async def _settle(self, job: Job) -> None:
        """The report is settled: archive the job for good, then stop polling it; the Redis record stays for
        ``RETENTION_S``. If archiving fails the job stays active and the next visit tries again."""
        try:
            await self._archive(job, list(reversed(await self.events(job.id))))
        except Exception:
            LOGGER.exception("archiving sandbox job {} failed", job.id)
            return
        r = self._r()
        await r.srem(ACTIVE_KEY, job.id)  # pyright: ignore[reportGeneralTypeIssues]
        await r.expire(job_key(job.id), RETENTION_S)
        await r.expire(events_key(job.id), RETENTION_S)


@cache
def runner() -> JobRunner:
    return JobRunner()
