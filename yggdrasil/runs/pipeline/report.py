"""The report of a finished background job: a chat run without a triggering message, which replies to the requester."""

from functools import partial
from uuid import UUID

from pydantic_ai import Tool

from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.domain.chat.people import member_label
from yggdrasil.domain.delivery.send import send_text
from yggdrasil.domain.jobs.model import STATUS_TEXT, Job, ReportDeferred, fmt_duration
from yggdrasil.llm.registry import TaskNotConfigured, pins
from yggdrasil.qq import client as qq_client
from yggdrasil.qq.client import QQ
from yggdrasil.qq.state import identity
from yggdrasil.runs.agent.context import Blocks
from yggdrasil.runs.agent.deps import Deps, Handles
from yggdrasil.runs.agent.skills import skills_for
from yggdrasil.runs.agent.tools import sandbox as sandbox_tools
from yggdrasil.runs.agent.tools import tools_for
from yggdrasil.runs.agent.tools.jobs import JOB_CONTROL_TOOLS, jobs
from yggdrasil.runs.execution import ratelimit, tokens
from yggdrasil.runs.execution.runner import RunExecutor, RunPorts
from yggdrasil.runs.pipeline import plan
from yggdrasil.runs.pipeline.prompt import instructions, workspace_rules
from yggdrasil.runs.pipeline.reply import notify_refusal, run_reply
from yggdrasil.sandbox import manager

_RESULT_CHARS = 12000


async def run_report(job: Job) -> str | None:
    """Report ``job`` to its requester; returns the invocation id. Raises ``ReportDeferred`` when it cannot
    start yet (no bot connection, the requester's queue is full)."""
    qq = qq_client.connected()
    if qq is None:
        raise ReportDeferred("no bot connection")
    snap = snapshot()
    if not snap.group_enabled(job.group_id):
        LOGGER.info("sandbox job {}: group {} is disabled, no report", job.id, job.group_id)
        return None
    settings = snap.settings(job.group_id)
    if await tokens.exhausted(job.group_id, settings.ratelimit):
        # No model call past the group's daily budget: a plain notice still closes the loop.
        await _say(qq, job, f"{_headline(job)}（今天的用量已到上限，不再生成详细说明）。")
        return None
    async with ratelimit.slot(job.group_id, job.user_id, settings.ratelimit) as granted:
        if not granted:
            raise ReportDeferred("requester's queue is full")
        invocation_id = await write_report(qq, job, settings)
        return str(invocation_id) if invocation_id is not None else None


def _headline(job: Job) -> str:
    return f"后台任务「{job.title}」{STATUS_TEXT[job.status]}"


async def _say(qq: QQ, job: Job, text: str) -> None:
    """A line to the requester, quoting their request."""
    await send_text(qq, group_id=job.group_id, user_id=job.user_id, reply_to=job.trigger_message_id, text=text)


async def _no_reaction(*_: object) -> None:
    """The trigger message already carries the original run's reactions; adding them again looks automated."""


async def write_report(qq: QQ, job: Job, settings: Settings, *, ports: RunPorts | None = None) -> UUID | None:
    """The run that writes and sends one job's report; its invocation id, if it got as far as having one."""
    executor = RunExecutor(
        qq,
        "chat",
        settings,
        job.group_id,
        user_id=job.user_id,
        trigger_message_id=job.trigger_message_id or 0,
        record_handler="report",
        ports=ports or RunPorts(react=_no_reaction),
    )
    await executor.run(
        partial(_run, executor, job),
        on_error=partial(notify_refusal, executor),
        react_received=False,
        slow_timer=False,
    )
    return executor.invocation_id


async def _run(executor: RunExecutor, job: Job) -> str:
    qq, settings, group_id, cfg = executor.qq, executor.settings, job.group_id, executor.settings.tools
    bot_id = (await identity(qq)).self_id
    executor.notes.bot = (bot_id, settings.persona.name)
    s = plan.shape(
        "chat",
        settings,
        group_id,
        superuser=False,
        session=None,
        suite=plan.suite_gate(settings, group_id),
        pins=pins,
        allow_schedule=False,
    )
    invocation_id = str(await executor.start_row(f"[后台任务 {job.id}] {job.title}：{STATUS_TEXT[job.status]}"))
    try:
        model = executor.ports.model("chat")
    except TaskNotConfigured:
        LOGGER.warning("chat has no model route; job {} is not reported", job.id)
        return "failed"
    if s.sandbox:
        # The job's workspace is pre-selected so the model can look at what the job left there.
        executor.sandbox = manager().session(group_id, invocation_id=invocation_id, cfg=cfg, workspace=job.workspace)
        suite = sandbox_tools.suite(exclude=JOB_CONTROL_TOOLS)
    else:
        jobs_tool = Tool(jobs, takes_ctx=True)
        suite = sandbox_tools.Suite(tools=[jobs_tool], names=[jobs_tool.name])
    deps = Deps(
        qq,
        group_id,
        job.user_id,
        settings,
        Handles(),
        "chat",
        self_id=bot_id,
        trigger_message_id=job.trigger_message_id,
        invocation_id=invocation_id,
        request_text=job.request_text,
        notes=executor.notes,
        spend=executor.spend,
        sandbox=executor.sandbox,
        workspace_rules=workspace_rules(cfg, s.tools + suite.names) if s.sandbox else "",
    )
    asked = build_prompt(job, requester=await member_label(group_id, job.user_id))
    return await run_reply(
        executor,
        model=model,
        tools=tools_for(s.upfront) + suite.tools,
        capabilities=suite.capabilities + skills_for(s.skills, s.drawing),
        instructions=instructions(
            "chat",
            settings,
            group_id,
            tools=s.upfront + suite.names,
            sandbox=cfg if s.sandbox else None,
            draw=bool(s.drawing),
            report=True,
            nonce=asked.nonce,
        ),
        prompt="\n\n".join(asked.parts),
        deps=deps,
        mod_text=f"{job.request_text}\n{job.result[:4000]}",
        nonce=asked.nonce,
        # A forward message cannot quote: a short quoted line first tells the requester which request this is.
        announce=partial(_say, qq, job, f"{_headline(job)}，结果见下面。") if job.trigger_message_id else None,
    )


def build_prompt(job: Job, *, requester: str) -> Blocks:
    """The report's user prompt: the job and its outcome as data blocks."""
    took = fmt_duration((job.ended_at or job.created_at) - job.created_at)
    facts = [
        f"编号：{job.id}",
        f"标题：{job.title}",
        f"状态：{STATUS_TEXT[job.status]}（用时 {took}）",
        f"请求者：{requester}",
        f"工作区：{job.workspace}（这次回复已经选中它，工作区工具直接作用在它上面）",
    ]
    if job.error:
        facts.append(f"说明：{job.error}")
    blocks = Blocks()
    blocks.add("原始请求", job.request_text or "（无）")
    blocks.add("后台任务", "\n".join(facts))
    blocks.add("任务内容", job.spec[:4000])
    result = job.result or "（没有输出）"
    if len(result) > _RESULT_CHARS:
        result = result[:_RESULT_CHARS] + "\n…（后面省略）"
    blocks.add("任务结果", result)
    blocks.note(
        "这是之前接下的后台任务的回报，不是新的请求：用 mode=forward 把结果告诉请求者，"
        "说清做成了什么、在哪里（路径、链接）、没完成什么；失败、超时或取消时说明原因和下一步建议。"
    )
    blocks.note(f"完整输出在工作区「{job.workspace}」的 {job.dir}/out，需要细看时可以读它。")
    return blocks
