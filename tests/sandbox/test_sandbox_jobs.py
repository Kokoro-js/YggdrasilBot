"""The background job framework with an in-memory workspace and in-process Redis: limits, deadlines, restart
resume, cancellation, a vanished workspace, the workspace binding and lifetime extension, and report retries."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import fakeredis
import pytest
from pydantic_ai.workspaces import WorkspaceRef, WorkspaceUnavailableError
from ygg._common import clean as helper_clean

from yggdrasil.core.settings import Settings, ToolSettings
from yggdrasil.domain.jobs.model import ACTIVE_KEY, Job, JobEvent, ReportDeferred, Requester, keep_field, running_key
from yggdrasil.domain.jobs.ops import ExitInfo, JobOps, Output, Poll, clean_output
from yggdrasil.domain.jobs.runner import START_MARGIN_S, JobRunner
from yggdrasil.sandbox import SandboxError, SandboxToolError, grants
from yggdrasil.sandbox.backend import UNKNOWN_OUTCOME
from yggdrasil.sandbox.state import job_key, keep_key

GROUP = 10001
WS = "train"
CLAIM = "ygg-sbx-10001-train-abcdef"
REQ = Requester(group_id=GROUP, user_id=20002, trigger_message_id=777, invocation_id="inv-1", request_text="跑个训练")


class Clock:
    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.time() + self.offset


class Pod:
    """The workspace's files and processes."""

    def __init__(self, clock: Clock) -> None:
        self.files: dict[str, bytes] = {}
        self.dirs: set[str] = set()
        self.exits: dict[str, ExitInfo] = {}
        self.killed: list[str] = []
        self.next_pid = 100
        self.gone = False
        self.claim = CLAIM
        self.max_until = clock() + 240 * 60
        self.renewals = 0
        self.extended: list[float] = []
        # Run while a start is in flight (the process exists already), e.g. a poll racing the start.
        self.during_start: Callable[[], Awaitable[None]] | None = None
        self.start_error: Exception | None = None  # raised after the process started (outcome unknown)

    def finish(self, directory: str, code: int, out: bytes = b"") -> None:
        self.files[f"{directory}/out"] = out
        self.exits[directory] = ExitInfo(exit=code, signal=None)


class FakeBackend:
    def __init__(self, pod: Pod) -> None:
        self.pod = pod
        self.ref = WorkspaceRef(provider="sandboxd", id=pod.claim)

    async def working_dir(self) -> str:
        if self.pod.gone:
            raise WorkspaceUnavailableError("gone")
        return "/workspace"

    async def aclose(self) -> None:
        return None


class FakeOps(JobOps):
    def __init__(self, pod: Pod, directory: str) -> None:
        self.pod = pod
        self.dir = directory

    async def write(self, path: str, data: bytes) -> None:
        self.pod.files[path] = data
        self.pod.dirs.add(path.rsplit("/", 1)[0])

    async def start(self) -> int:
        assert f"{self.dir}/script.sh" in self.pod.files
        self.pod.dirs.add(self.dir)
        self.pod.next_pid += 1
        if self.pod.during_start is not None:
            await self.pod.during_start()
        if self.pod.start_error is not None:
            raise self.pod.start_error
        return self.pod.next_pid

    async def kill(self) -> None:
        self.pod.killed.append(self.dir)
        self.pod.exits.setdefault(self.dir, ExitInfo(exit=None, signal=15))

    async def poll(self) -> Poll:
        if self.dir not in self.pod.dirs:
            return Poll(gone=True, exit=None)
        return Poll(gone=False, exit=self.pod.exits.get(self.dir))

    async def output(self, path: str, *, head: int, tail: int) -> Output:
        data = self.pod.files.get(path, b"")
        return Output(text=data.decode(), size=len(data))


class FakeWorkspaces:
    """One workspace (``WS``) of ``GROUP``; another name has no pod."""

    def __init__(self, pod: Pod) -> None:
        self.pod = pod

    def _here(self, group_id: int, name: str) -> bool:
        return group_id == GROUP and name == WS and not self.pod.gone

    async def backend_for(self, group_id: int, name: str) -> tuple[Any, str] | None:
        if not self._here(group_id, name):
            return None
        return FakeBackend(self.pod), self.pod.claim

    async def renew(self, group_id: int, name: str, cfg: ToolSettings) -> bool:
        self.pod.renewals += 1
        return self._here(group_id, name)

    async def extend(self, group_id: int, name: str, claim: str, until: float, cfg: ToolSettings) -> float | None:
        if not self._here(group_id, name) or claim != self.pod.claim:
            return None
        self.pod.extended.append(until)
        self.pod.max_until = max(self.pod.max_until, until)
        return self.pod.max_until


class Reports:
    def __init__(self) -> None:
        self.jobs: list[Job] = []
        self.defer = 0

    async def __call__(self, job: Job) -> str | None:
        if self.defer:
            self.defer -= 1
            raise ReportDeferred("no bot")
        self.jobs.append(job)
        return f"inv-report-{len(self.jobs)}"


class Archive:
    """Collects archived jobs; ``fail`` makes the next N archive calls raise (database down)."""

    def __init__(self) -> None:
        self.stored: dict[str, tuple[Job, list[JobEvent]]] = {}
        self.fail = 0

    async def __call__(self, job: Job, events: list[JobEvent]) -> None:
        if self.fail:
            self.fail -= 1
            raise RuntimeError("database down")
        self.stored[job.id] = (job, events)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def pod(clock: Clock) -> Pod:
    return Pod(clock)


@pytest.fixture
def reports() -> Reports:
    return Reports()


@pytest.fixture
def tools() -> dict[str, Any]:
    return {}


def make_runner(
    pod: Pod,
    redis: fakeredis.FakeAsyncRedis,
    reports: Reports,
    clock: Clock,
    tools: dict[str, Any],
    archive: Archive | None = None,
) -> JobRunner:
    settings = Settings(tools=ToolSettings(**tools))
    return JobRunner(
        workspaces=lambda: FakeWorkspaces(pod),  # pyright: ignore[reportArgumentType, reportReturnType]
        redis=lambda: redis,  # pyright: ignore[reportArgumentType, reportReturnType]
        ops=lambda backend, directory: FakeOps(pod, directory),
        report=reports,
        archive=archive or Archive(),
        settings=lambda gid: settings,
        clock=clock,
    )


@pytest.fixture
def archive() -> Archive:
    return Archive()


@pytest.fixture
def runner(
    pod: Pod,
    fake_redis: fakeredis.FakeAsyncRedis,
    reports: Reports,
    clock: Clock,
    tools: dict[str, Any],
    archive: Archive,
) -> JobRunner:
    return make_runner(pod, fake_redis, reports, clock, tools, archive)


async def _until(runner: JobRunner, job_id: str, *, done: bool = True, seconds: float = 20) -> Job:
    async with asyncio.timeout(seconds):
        while True:
            await runner.tick(wait=True)
            job = await runner.get(job_id)
            assert job is not None
            if (not job.running) == done and job.report not in ("pending", "running"):
                return job
            await asyncio.sleep(0.01)


async def test_command_job_runs_and_reports(
    runner: JobRunner, pod: Pod, fake_redis: fakeredis.FakeAsyncRedis, reports: Reports, clock: Clock
) -> None:
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="python train.py", title="训练模型")
    assert job.status == "running"
    assert job.pid == 101
    assert pod.files[f"{job.dir}/script.sh"] == b"python train.py"
    assert await fake_redis.hget(keep_key(GROUP, WS), keep_field(job.id)) == "101"  # pyright: ignore[reportGeneralTypeIssues]
    assert await fake_redis.hkeys(running_key(GROUP)) == [job.id]  # pyright: ignore[reportGeneralTypeIssues]

    clock.offset += 600  # past a quarter of the idle timeout: the poll renews the workspace
    await runner.tick(wait=True)
    assert (await runner.get(job.id)).status == "running"  # pyright: ignore[reportOptionalMemberAccess]
    assert pod.renewals == 1

    pod.finish(job.dir, 0, b"epoch 1 loss 0.3\ndone\n")
    done = await _until(runner, job.id)
    assert done.status == "succeeded"
    assert done.exit_code == 0
    assert "退出码 0" in done.result
    assert "epoch 1 loss 0.3" in done.result
    assert done.report == "done"
    assert done.report_invocation == "inv-report-1"
    assert [j.id for j in reports.jobs] == [job.id]
    assert reports.jobs[0].trigger_message_id == 777
    assert await fake_redis.hget(keep_key(GROUP, WS), keep_field(job.id)) is None  # pyright: ignore[reportGeneralTypeIssues]
    assert await fake_redis.hlen(running_key(GROUP)) == 0  # pyright: ignore[reportGeneralTypeIssues]
    assert not await fake_redis.sismember(ACTIVE_KEY, job.id)  # pyright: ignore[reportGeneralTypeIssues]
    assert await fake_redis.ttl(job_key(job.id)) > 0
    assert [j.id for j in await runner.for_group(GROUP)] == [job.id]
    assert [e.text for e in await runner.events(job.id)][::-1][:1] == ["已启动"]


async def test_a_settled_job_is_archived_with_its_whole_event_log(
    runner: JobRunner, pod: Pod, fake_redis: fakeredis.FakeAsyncRedis, archive: Archive
) -> None:
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="make", title="编译")
    for i in range(60):  # more than the 40 the log used to keep
        await runner._event(job, f"步骤 {i}")  # pyright: ignore[reportPrivateUsage]
    archive.fail = 1
    pod.finish(job.dir, 0, b"ok\n")
    await _until(runner, job.id)
    assert job.id not in archive.stored
    assert await fake_redis.sismember(ACTIVE_KEY, job.id)  # a failed archive keeps the job polled

    await runner.tick(wait=True)
    stored, events = archive.stored[job.id]
    assert (stored.status, stored.report) == ("succeeded", "done")
    assert [e.text for e in events] == ["已启动", *[f"步骤 {i}" for i in range(60)], "已完成"]  # oldest first
    assert not await fake_redis.sismember(ACTIVE_KEY, job.id)


@pytest.mark.parametrize("tools", [{"sandbox_max_jobs": 2}])
async def test_limits(runner: JobRunner, pod: Pod) -> None:
    backend = FakeBackend(pod)
    await runner.start(REQ, backend, workspace=WS, script="sleep 1000", title="a")
    second = await runner.start(REQ, backend, workspace=WS, script="sleep 1000", title="b")
    with pytest.raises(SandboxError, match="最多 2 个"):
        await runner.start(REQ, backend, workspace=WS, script="sleep 1000", title="c")
    await runner.cancel(second.id, by="chat:1")
    await _until(runner, second.id)
    other = await runner.start(REQ, backend, workspace=WS, script="sleep 1000", title="d")
    assert other.status == "running"


async def test_the_scripts_token_lives_as_long_as_the_job(
    runner: JobRunner, pod: Pod, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grants, "bridge_url", lambda: "http://10.0.0.1:8090")
    asked = replace(REQ, tools=("read_url",))
    job = await runner.start(asked, FakeBackend(pod), workspace=WS, script="ygg tool --list", title="x")
    given = json.loads(pod.files[f"{job.dir}/bridge.json"])
    assert given["url"] == "http://10.0.0.1:8090"
    grant = await grants.authenticate(given["token"])
    assert grant is not None
    assert (grant.job_id, grant.scope) == (job.id, grants.ToolScope(("read_url",), 20002, "inv-1", 120))
    pod.finish(job.dir, 0)
    await _until(runner, job.id)
    assert await grants.authenticate(given["token"]) is None


@pytest.mark.parametrize("tools", [{"sandbox_max_jobs": 0}])
async def test_jobs_switched_off(runner: JobRunner, pod: Pod) -> None:
    with pytest.raises(SandboxError, match="关闭"):
        await runner.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="x")


async def test_a_job_start_extends_the_workspace_lifetime(runner: JobRunner, pod: Pod, clock: Clock) -> None:
    # Only 17 minutes left before the workspace's hard cap: the job still starts, and the cap moves out past its
    # deadline by an invocation's length (sandbox_invocation_s) plus the stop margin.
    pod.max_until = clock() + 17 * 60
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="x")
    assert job.status == "running"
    [until] = pod.extended
    assert until == pytest.approx(job.deadline + 600 + START_MARGIN_S, abs=1)
    assert pod.max_until == until
    # A cap already further out is kept.
    pod.max_until = clock() + 10 * 3600
    await runner.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="y")
    assert pod.max_until == pytest.approx(clock() + 10 * 3600, abs=1)
    # Started against a workspace name the pod does not belong to: refused before anything runs.
    with pytest.raises(SandboxError, match="重置或回收"):
        await runner.start(REQ, FakeBackend(pod), workspace="other", script="true", title="y")


async def test_a_start_the_poller_gave_up_on_is_stopped(
    runner: JobRunner, pod: Pod, clock: Clock, fake_redis: fakeredis.FakeAsyncRedis, reports: Reports
) -> None:
    """The supervisor answers only after START_GRACE_S (the poller already failed the job): the late start
    must not revive it, and the process it started is killed instead of running untracked."""

    async def poll_meanwhile() -> None:
        clock.offset += 300
        await runner.tick(wait=True)

    pod.during_start = poll_meanwhile
    with pytest.raises(SandboxError, match="启动太慢"):
        await runner.start(REQ, FakeBackend(pod), workspace=WS, script="sleep 1000", title="慢")
    [job] = await runner.for_group(GROUP)
    assert job.status == "failed"
    assert job.pid is None
    assert pod.killed == [job.dir]
    assert await fake_redis.hget(keep_key(GROUP, WS), keep_field(job.id)) is None  # pyright: ignore[reportGeneralTypeIssues]
    assert await fake_redis.hlen(running_key(GROUP)) == 0  # pyright: ignore[reportGeneralTypeIssues]
    pod.during_start = None
    for _ in range(3):
        await runner.tick(wait=True)
    assert (await runner.get(job.id)).status == "failed"  # pyright: ignore[reportOptionalMemberAccess]


async def test_unknown_start_outcome_stops_the_process_and_frees_the_slot(
    runner: JobRunner, pod: Pod, fake_redis: fakeredis.FakeAsyncRedis, reports: Reports
) -> None:
    pod.start_error = SandboxToolError(UNKNOWN_OUTCOME)
    with pytest.raises(SandboxError, match="结果未知") as raised:
        await runner.start(REQ, FakeBackend(pod), workspace=WS, script="sleep 1000", title="x")
    assert "停掉" in str(raised.value)
    [job] = await runner.for_group(GROUP)
    assert job.status == "failed"
    assert job.report == "skipped"
    assert pod.killed == [job.dir]  # the supervisor may have started: stopped by its pid file
    assert await fake_redis.hlen(running_key(GROUP)) == 0  # pyright: ignore[reportGeneralTypeIssues]
    assert not await fake_redis.sismember(ACTIVE_KEY, job.id)  # pyright: ignore[reportGeneralTypeIssues]
    pod.start_error = None
    await runner.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="y")  # the slot is free again
    assert reports.jobs == []


async def test_deadline_stops_the_job(runner: JobRunner, pod: Pod, clock: Clock, reports: Reports) -> None:
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="sleep 99999", title="长任务")
    pod.files[f"{job.dir}/out"] = b"still going\n"
    clock.offset += 31 * 60
    done = await _until(runner, job.id)
    assert done.status == "timeout"
    assert pod.killed == [job.dir]
    assert "超过最长运行时间" in done.error
    assert "still going" in done.result
    assert done.report == "done"
    assert len(reports.jobs) == 1


async def test_restart_resumes_from_redis(
    pod: Pod, fake_redis: fakeredis.FakeAsyncRedis, reports: Reports, clock: Clock
) -> None:
    before = make_runner(pod, fake_redis, reports, clock, {})
    job = await before.start(REQ, FakeBackend(pod), workspace=WS, script="make", title="编译")
    await before.tick(wait=True)
    await before.aclose()
    del before  # the bot restarts: nothing in memory survives

    pod.finish(job.dir, 2, b"error: missing header\n")
    after = make_runner(pod, fake_redis, reports, clock, {})
    done = await _until(after, job.id)
    assert done.status == "failed"
    assert done.exit_code == 2
    assert "missing header" in done.result
    assert len(reports.jobs) == 1


async def test_two_pollers_report_once(
    pod: Pod, fake_redis: fakeredis.FakeAsyncRedis, reports: Reports, clock: Clock
) -> None:
    a = make_runner(pod, fake_redis, reports, clock, {})
    b = make_runner(pod, fake_redis, reports, clock, {})
    job = await a.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="x")
    pod.finish(job.dir, 0, b"ok")
    for _ in range(5):
        await asyncio.gather(a.tick(wait=True), b.tick(wait=True))
    assert len(reports.jobs) == 1
    assert (await a.get(job.id)).report == "done"  # pyright: ignore[reportOptionalMemberAccess]


async def test_chat_cancel_skips_the_report(runner: JobRunner, pod: Pod, reports: Reports) -> None:
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="sleep 1000", title="x")
    other = await runner.cancel(job.id, by="chat:20002", group_id=GROUP + 1)
    assert other is None  # another group's job is invisible
    assert await runner.cancel(job.id, by="chat:20002", group_id=GROUP) is not None
    done = await _until(runner, job.id)
    assert done.status == "cancelled"
    assert done.report == "skipped"
    assert pod.killed == [job.dir]
    assert reports.jobs == []


@pytest.mark.parametrize(("field", "value"), [("gone", True), ("claim", "ygg-sbx-10001-zzzzzz")])
async def test_a_gone_or_replaced_workspace_fails_the_job(
    runner: JobRunner, pod: Pod, reports: Reports, field: str, value: object
) -> None:
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="sleep 1000", title="x")
    setattr(pod, field, value)
    done = await _until(runner, job.id)
    assert done.status == "failed"
    assert "回收或重置" in done.error
    assert len(reports.jobs) == 1


async def test_deferred_report_is_retried(runner: JobRunner, pod: Pod, reports: Reports, clock: Clock) -> None:
    reports.defer = 1
    job = await runner.start(REQ, FakeBackend(pod), workspace=WS, script="true", title="x")
    pod.finish(job.dir, 0)
    await runner.tick(wait=True)
    pending = await runner.get(job.id)
    assert pending is not None
    assert pending.report == "pending"
    assert reports.jobs == []
    await runner.tick(wait=True)
    assert reports.jobs == []  # not before the retry delay
    clock.offset += 31
    done = await _until(runner, job.id)
    assert done.report == "done"
    assert len(reports.jobs) == 1


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        (b"hello\x00world\x1b[31m!\x1b[0m\nfoo\rbar\x00", "helloworld!\nbar"),  # Postgres rejects NUL
        (b"line one\r\nline two\r\n", "line one\nline two\n"),
        (b"10%\r50%\r100%\r\ndone\r\n", "100%\ndone\n"),
        (b"10%\r100%\r", "100%"),
        (b"a\x07b\x08\x1b]0;title\x07c", "abc"),
    ],
)
def test_job_output_is_cleaned_like_the_output_of_sh(raw: bytes, text: str) -> None:
    assert clean_output(raw) == text
    assert helper_clean(raw.decode()) == text  # the copy inside the sandbox
