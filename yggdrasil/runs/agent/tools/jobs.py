"""Background job tools for chat (part of the sandbox suite): ``background``, ``jobs``, ``cancel_job``. The jobs
themselves live in ``yggdrasil.domain.jobs.runner``; a finished job reports back through a synthetic chat invocation
(``yggdrasil.runs.pipeline.report``), which keeps only ``jobs``."""

import time
from collections.abc import Awaitable, Callable

from pydantic_ai import RunContext, Tool

from yggdrasil.core.errors import ToolError
from yggdrasil.domain.jobs.model import STATUS_TEXT, Job, Requester, fmt_duration
from yggdrasil.domain.jobs.runner import runner
from yggdrasil.runs.agent.bridge import allowed_tools
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.agent.tools.base import ToolResult, chat_tool, group_of, session_of

JOB_CONTROL_TOOLS = frozenset({"background", "cancel_job"})
"""Tools a report invocation must not get (it may only look at jobs)."""
_CANCEL_WAIT_S = 20.0


def _requester(deps: Deps) -> Requester:
    """Who asks for a job, with this run's handles and tool bridge tools for the job's code."""
    assert deps.group_id is not None
    return Requester(
        group_id=deps.group_id,
        user_id=deps.user_id,
        trigger_message_id=deps.trigger_message_id,
        invocation_id=deps.invocation_id,
        request_text=deps.request_text,
        handles=deps.handles.dump(),
        tools=allowed_tools(deps.settings, deps.group_id),
    )


def _started(job: Job) -> str:
    minutes = int((job.deadline - job.created_at) // 60)
    return (
        f"已在工作区「{job.workspace}」后台开始任务 {job.id}「{job.title}」，最长 {minutes} 分钟"
        "（工作区会保留到它结束）。结束后会自动在群里回复请求者结果，不用等它。"
        "现在直接回复群友：任务已经开始、大概要做什么、做完会自动通知；不要编造结果。"
    )


@chat_tool("background")
async def background(ctx: RunContext[Deps], script: str, title: str) -> ToolResult:
    """在当前选中的工作区后台运行一段 bash 脚本，不等它结束：用于要跑几分钟以上的单个长命令（训练、批量下载、
    长测试、大文件转换）。脚本在 /workspace 下执行，输出记到文件里；结束后会自动在群里把结果（退出码和输出的
    头尾）回复给请求者。title 是一句话的任务名（≤20 字）。几十秒能跑完的命令直接用 sh，不要用这个。"""
    session = session_of(ctx)
    if not script.strip():
        raise ToolError("脚本不能为空")
    name = await session.require()
    job = await runner().start(_requester(ctx.deps), session.backend, workspace=name, script=script, title=title)
    return _started(job)


def describe_job(job: Job, *, now: float) -> str:
    """One job for the model: id, status, timing, and an excerpt of its result."""
    head = f"- {job.id}「{job.title}」（工作区 {job.workspace}）{STATUS_TEXT[job.status]}"
    if job.running:
        head += f"，已运行 {fmt_duration(now - job.created_at)}，最多还剩 {fmt_duration(job.deadline - now)}"
        if job.cancel:
            head += "（正在取消）"
    elif job.ended_at is not None:
        head += f"，用时 {fmt_duration(job.ended_at - job.created_at)}，{fmt_duration(now - job.ended_at)}前结束"
    lines = [head]
    if not job.running:
        if job.error:
            lines.append(f"  原因：{job.error[:300]}")
        if job.result:
            lines.append(f"  结果摘要：{job.result[:300]}")
    return "\n".join(lines)


@chat_tool("jobs")
async def jobs(ctx: RunContext[Deps]) -> ToolResult:
    """查看本群的后台任务（运行中的和最近结束的）：编号、状态、用时、结果摘要。"""
    items = await runner().for_group(group_of(ctx, "只有群聊有后台任务"), limit=8)
    if not items:
        return "本群最近没有后台任务"
    now = time.time()
    return "\n".join(describe_job(j, now=now) for j in items)


@chat_tool("cancel_job")
async def cancel_job(ctx: RunContext[Deps], job_id: str) -> ToolResult:
    """取消本群一个正在运行的后台任务（job_id 是任务编号，可以先用 jobs 查）。群友要求停掉、取消时用。
    取消后不会再自动回报，这次回复里直接告诉群友已经停了。"""
    group_id = group_of(ctx, "只有群聊有后台任务")
    r = runner()
    job = await r.cancel(job_id.strip().lower(), by=f"chat:{ctx.deps.user_id}", group_id=group_id)
    if job is None:
        raise ToolError(f"本群没有编号为 {job_id} 的后台任务")
    if not job.running:
        return f"任务 {job.id} 已经结束了（{STATUS_TEXT[job.status]}），不用取消"
    done = await r.wait_finished(job.id, within=_CANCEL_WAIT_S)
    if done is not None and not done.running:
        return f"已取消任务 {job.id}「{job.title}」。\n" + describe_job(done, now=time.time())
    return f"已请求取消任务 {job.id}「{job.title}」，几秒内会停下。"


def job_tools() -> list[Tool[Deps]]:
    """The job tools of the sandbox suite."""
    fns: list[Callable[..., Awaitable[ToolResult]]] = [background, jobs, cancel_job]
    return [Tool(fn, takes_ctx=True) for fn in fns]
