"""The ``qq`` skill (``agent.skills``): offered on demand in the group chat runs that enable it, usable once the model
loads it, and still loaded in a reply that continues an answer which loaded it."""

from types import SimpleNamespace
from typing import Any, cast

from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.workspaces import FileEntry

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from tests.support.run import Script
from yggdrasil.core.schema import BotReply
from yggdrasil.core.settings import Settings, ToolSettings
from yggdrasil.runs.agent.deps import Deps, Handles
from yggdrasil.runs.agent.skills import qq as qq_skill
from yggdrasil.runs.agent.skills import skill_names, skills_for
from yggdrasil.runs.agent.skills.qq import upload_file
from yggdrasil.sandbox import Session

GROUP, SELF, ALICE = fresh_group(), 10000, 20001
QQ_TOOLS = {"member_info", "group_info", "get_avatar", "group_files", "upload_file", "nudge", "bot_status"}
SKILLED = Settings.model_validate({"tools": {"skills": ["qq"]}})
LOAD = ToolCallPart("load_capability", {"id": "qq"})
DONE = ToolCallPart("final_result", {"mode": "done"})


def _call(name: str, **args: Any) -> ToolCallPart:
    return ToolCallPart(name, args)


def _agent(script: Script, skills: list[str]) -> Agent[Deps, BotReply]:
    """The chat agent as ``pipeline.invoke`` builds it, with these skills."""
    return Agent(FunctionModel(script), output_type=BotReply, deps_type=Deps, capabilities=skills_for(skills))


def _deps(qq: FakeQQ, **fields: Any) -> Deps:
    return Deps(qq, GROUP, ALICE, SKILLED, Handles(), "chat", self_id=SELF, **fields)


def test_only_group_chat_runs_that_enable_it_get_the_skill() -> None:
    assert "qq" in skill_names(SKILLED, "chat", GROUP)  # job reports run as group chat too
    assert "qq" not in skill_names(SKILLED, "chat", None)  # private chat
    assert skill_names(SKILLED, "tldr", GROUP) == []
    assert "qq" not in skill_names(Settings(), "chat", GROUP)  # off unless a group turns it on
    deduped = skill_names(Settings.model_validate({"tools": {"skills": ["qq", "nope", "qq"]}}), "chat", GROUP)
    assert deduped.count("qq") == 1
    assert "nope" not in deduped


async def test_the_model_sees_the_catalog_line_until_it_loads_the_skill_and_can_then_call_its_tools() -> None:
    script = Script(LOAD, [_call("get_avatar")], DONE)
    deps = _deps(FakeQQ())
    await _agent(script, ["qq"]).run("把群头像发我看看", deps=deps)

    assert qq_skill.DESCRIPTION in script.instructions[0]
    assert qq_skill.INSTRUCTIONS not in script.instructions[0]
    assert not script.tools[0].keys() & QQ_TOOLS
    injected = "\n".join(str(p.content) for p in script.seen[1][-1].parts if isinstance(p, UserPromptPart))
    assert qq_skill.INSTRUCTIONS in injected
    assert script.tools[1].keys() >= QQ_TOOLS
    assert script.returned(2, "get_avatar") == ["本群的头像：img#1"]
    avatar = deps.handles.get("img#1")
    assert avatar is not None
    # A handle with a source: view_image and the reply fetch it through the SSRF guard.
    assert avatar.data == {"url": f"https://p.qlogo.cn/gh/{GROUP}/{GROUP}/640/", "source": "qq"}
    assert deps.spend.calls["get_avatar"] == 1


async def test_nudge_pokes_the_requester_once_per_run() -> None:
    qq = FakeQQ({"nudge": None})
    # Two pokes in parallel, then another one.
    script = Script(LOAD, [_call("nudge"), _call("nudge")], [_call("nudge")], DONE)
    deps = _deps(qq)
    result = await _agent(script, ["qq"]).run("戳我一下", deps=deps)

    assert script.tools[1]["nudge"].parameters_json_schema.get("properties", {}) == {}  # no one else to poke
    assert qq.called("nudge") == [{"group_id": GROUP, "user_id": ALICE}]
    refused = "[工具错误] 这次请求已经戳过了，只能戳一次"
    assert sorted(script.returned(2, "nudge")) == sorted(["已经戳了请求者一下", refused])
    assert script.returned(3, "nudge") == [refused]
    assert result.output.mode == "done"
    assert deps.actions == [f"nudge {ALICE}"]


async def test_a_failed_nudge_is_no_action() -> None:
    qq = FakeQQ({"nudge": RuntimeError("戳不了")})
    script = Script(LOAD, [_call("nudge")], DONE)
    deps = _deps(qq)
    await _agent(script, ["qq"]).run("戳我一下", deps=deps)
    assert script.returned(2, "nudge") == ["[工具错误] RuntimeError: 戳不了"]
    assert deps.actions == []  # mode=done would claim nothing was done


class Workspace:
    """The selected workspace's files as the sandbox backend serves them to ``Session``."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    async def stat(self, path: str) -> FileEntry:
        if path not in self.files:
            raise FileNotFoundError(2, "No such file or directory", path)
        return FileEntry(name=path.rsplit("/", 1)[-1], path=path, is_dir=False, size=len(self.files[path]))

    async def read_bytes(self, path: str) -> bytes:
        return self.files[path]


def _session(files: dict[str, bytes]) -> Session:
    session = Session(cast(Any, SimpleNamespace(token="t")), GROUP, invocation_id=None, cfg=ToolSettings())
    session.backend = cast(Any, Workspace(files))
    return session


async def test_upload_file_sends_a_workspace_file_to_the_group_files() -> None:
    qq = FakeQQ({"upload_group_file": "file-1"})
    session = _session(
        {
            "/workspace/out/report.pdf": b"%PDF-1.7 report",
            "/workspace/out/big.bin": b"\0" * (20 * 1024 * 1024 + 1),
        }
    )
    ctx = run_ctx(qq=qq, group_id=GROUP, user_id=ALICE, self_id=SELF, sandbox=session)

    assert (
        await upload_file(ctx, "out/report.pdf", folder="/reports") == "已上传到群文件夹 /reports：report.pdf（15 B）"
    )
    named = await upload_file(ctx, "/workspace/out/report.pdf", name="../周报.pdf")
    assert named == "已上传到群文件根目录：周报.pdf（15 B）"
    assert qq.called("upload_group_file") == [
        {"group_id": GROUP, "data": b"%PDF-1.7 report", "name": "report.pdf", "folder_id": "/reports"},
        {"group_id": GROUP, "data": b"%PDF-1.7 report", "name": "周报.pdf", "folder_id": None},
    ]
    assert ctx.deps.actions == ["upload_file report.pdf", "upload_file 周报.pdf"]

    too_big = await upload_file(ctx, "out/big.bin")
    assert isinstance(too_big, str)
    assert too_big.startswith("[工具错误] 文件太大")
    missing = await upload_file(ctx, "out/nothing.txt")
    assert isinstance(missing, str)
    assert missing.startswith("[工具错误] 读取失败：文件不存在")
    no_workspace = run_ctx(qq=qq, group_id=GROUP, user_id=ALICE, self_id=SELF)
    assert await upload_file(no_workspace, "out/report.pdf") == "[工具错误] 这个群没开工作区，没法上传文件"
    assert len(qq.called("upload_group_file")) == 2
    assert len(ctx.deps.actions) == 2
