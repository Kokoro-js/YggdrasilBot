"""The ``draw`` skill: a chat run offers its picture tools (``render_*``, ``generate_image``) on demand, and a model
that answers in text is told the reply's shape by us (``agent.schema.reply_format``)."""

from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from yggdrasil.agent.deps import Deps
from yggdrasil.agent.skills import draw, skills_for
from yggdrasil.agent.tools import tools_for
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.ops import agent as ops_agent
from yggdrasil.pipeline import invoke
from yggdrasil.pipeline.prompt import instructions, nonce_note
from yggdrasil.prompts import render
from yggdrasil.runtime import GroupInfo
from yggdrasil.schema import PLAIN_MAX_CHARS, PLAIN_MAX_IMAGES, BotReply, Section, SourceRef, reply_format
from yggdrasil.settings import Settings
from yggdrasil.triggers.index import Resolved

GROUP, SELF, ALICE = fresh_group(), 10002, 20001
CHAT = Resolved("chat", 2, "", (), "quoted_or_self", 0, False)
RENDER = ["render_mermaid", "render_markdown", "render_html"]
DONE = ToolCallPart("final_result", {"mode": "done"})


class Script:
    """A model that plays ``turns`` in order and keeps what each request offered, said and returned."""

    def __init__(self, *turns: ToolCallPart) -> None:
        self.turns = list(turns)
        self.offered: list[set[str]] = []
        self.instructions: list[str] = []
        self.returned: list[Any] = []
        self.prompts: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.offered.append({t.name for t in info.function_tools})
        self.instructions.append(info.instructions or "")
        self.returned += [p.content for p in messages[-1].parts if isinstance(p, ToolReturnPart)]
        self.prompts.append("\n".join(str(p.content) for p in messages[-1].parts if isinstance(p, UserPromptPart)))
        return ModelResponse(parts=[self.turns.pop(0)])


async def _run(script: Script, handler: str, enabled: list[str]) -> None:
    """A run with the ``enabled`` tools, split as ``pipeline.invoke`` splits them for ``handler``."""
    drawing = draw.skill_tools(handler, enabled)
    upfront = [name for name in enabled if name not in drawing]
    agent = Agent(
        FunctionModel(script),
        output_type=BotReply,
        deps_type=Deps,
        tools=tools_for(upfront),
        capabilities=skills_for([], drawing),
    )
    await agent.run("问个问题", deps=run_ctx().deps)


async def test_chat_offers_the_picture_tools_only_after_the_model_loads_them() -> None:
    script = Script(ToolCallPart("load_capability", {"id": "draw"}), DONE)
    await _run(script, "chat", ["read_url", *RENDER, "generate_image"])

    assert script.offered[0] == {"read_url", "load_capability"}
    assert draw.GENERATE_DESCRIPTION in script.instructions[0]  # the catalog line says what loading it is for
    assert script.offered[1] >= {*RENDER, "generate_image"}
    assert "render_markdown" in script.prompts[1]
    assert "generate_image" in script.prompts[1]


async def test_the_skill_says_nothing_about_a_tool_the_group_has_off() -> None:
    script = Script(ToolCallPart("load_capability", {"id": "draw"}), DONE)
    await _run(script, "chat", ["read_url", *RENDER])

    assert draw.GENERATE_DESCRIPTION not in script.instructions[0]
    assert "generate_image" not in script.offered[1]
    assert "generate_image" not in script.prompts[1]


async def test_a_chat_run_without_picture_tools_and_a_tldr_run_have_no_skill() -> None:
    plain = Script(DONE)
    await _run(plain, "chat", ["read_url"])
    assert plain.offered[0] == {"read_url"}

    tldr = Script(DONE)
    await _run(tldr, "tldr", ["read_url", *RENDER])
    assert tldr.offered[0] == {"read_url", *RENDER}  # at hand, as before


def test_the_reply_shape_names_every_field_of_the_reply() -> None:
    shape = reply_format()
    for model in (BotReply, Section, SourceRef):
        for name in model.model_fields:
            assert f'"{name}"' in shape, name


def test_the_reply_shape_gives_the_limits_of_a_plain_answer() -> None:
    # A chat request that replies to a tldr answer runs on the tldr instructions, which say nothing about plain.
    mode = next(line for line in reply_format().splitlines() if line.startswith("- mode"))
    assert f"{PLAIN_MAX_CHARS} 字" in mode
    assert f"{PLAIN_MAX_IMAGES} 张图" in mode


async def test_a_model_that_answers_in_text_is_told_the_shape_and_its_json_becomes_the_reply() -> None:
    told: list[str] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        told.append(info.instructions or "")
        return ModelResponse(parts=[TextPart('{"mode": "plain", "sections": [{"content": "四"}]}')])

    resolved = ResolvedModel("chat", FunctionModel(respond), {}, UsageLimits(), "test", prompted=True)
    m = incoming("2+2", group_id=GROUP, user_id=ALICE, self_id=SELF, to_me=True)
    inv = invoke.Invocator(FakeQQ(self_id=SELF), m, CHAT, "chat", "", Settings(), GROUP)
    agent = inv._agent(resolved, tools=[], capabilities=[], instructions="规则")  # pyright: ignore[reportPrivateUsage]
    result = await agent.run("2+2", deps=run_ctx().deps)

    assert result.output == BotReply(mode="plain", sections=[Section(content="四")])
    assert told[0].startswith("规则")
    assert reply_format() in told[0]
    assert '"properties"' not in told[0]  # pydantic-ai's JSON schema is not sent as well


FOUR = '{"mode": "plain", "sections": [{"content": "四"}]}'


@pytest.mark.parametrize(
    ("turns", "requests"),
    [
        (["\ufffd" + FOUR], 1),  # a stray character before the JSON
        (["The question is simple.\n" + FOUR], 1),
        ([f"```json\n{FOUR}\n```"], 1),  # fenced: pydantic-ai's own business, must keep working
        (["这题不用 JSON 也能答：四。", FOUR], 2),  # no JSON object at all still goes back for a rewrite
    ],
)
async def test_what_a_model_writes_before_its_json_answer_is_dropped(turns: list[str], requests: int) -> None:
    left = list(turns)

    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(left.pop(0))])

    resolved = ResolvedModel("chat", FunctionModel(respond), {}, UsageLimits(), "test", prompted=True)
    m = incoming("2+2", group_id=GROUP, user_id=ALICE, self_id=SELF, to_me=True)
    inv = invoke.Invocator(FakeQQ(self_id=SELF), m, CHAT, "chat", "", Settings(), GROUP)
    agent = inv._agent(resolved, tools=[], capabilities=[], instructions="规则")  # pyright: ignore[reportPrivateUsage]
    result = await agent.run("2+2", deps=run_ctx().deps)

    assert result.output == BotReply(mode="plain", sections=[Section(content="四")])
    assert result.usage.requests == requests


async def test_prompt_prefix_keeps_static_rules_before_group_context_and_nonce(snapshot) -> None:
    g1, g2 = fresh_group(), fresh_group()
    snapshot(
        groups={
            g1: GroupInfo(g1, "大厅群", True, {}),
            g2: GroupInfo(g2, "技术群", True, {}),
        },
    )
    settings = Settings()
    p1 = instructions("chat", settings, g1, tools=["web_search"], sandbox=None, draw=False, report=False, nonce="aaa")
    p2 = instructions("chat", settings, g1, tools=["web_search"], sandbox=None, draw=False, report=False, nonce="bbb")
    assert p1 == p2
    assert "aaa" not in p1
    assert "北京时间" not in p1.splitlines()[0]

    p_other = instructions(
        "chat", settings, g2, tools=["web_search"], sandbox=None, draw=False, report=False, nonce="ccc"
    )
    marker = "## 当前群聊"
    assert p1.split(marker, 1)[0] == p_other.split(marker, 1)[0]
    assert "大厅群" in p1.split(marker, 1)[1]
    assert "技术群" in p_other.split(marker, 1)[1]

    tldr1 = instructions("tldr", settings, g1, tools=["read_url"], sandbox=None, draw=False, report=False, nonce="aaa")
    tldr2 = instructions("tldr", settings, g2, tools=["read_url"], sandbox=None, draw=False, report=False, nonce="bbb")
    assert "北京时间" not in tldr1.splitlines()[0]
    assert tldr1.split(marker, 1)[0] == tldr2.split(marker, 1)[0]
    assert "大厅群" in tldr1.split(marker, 1)[1]
    assert "技术群" in tldr2.split(marker, 1)[1]

    told: list[str] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        told.append(info.instructions or "")
        return ModelResponse(parts=[TextPart('{"mode": "plain", "sections": [{"content": "好"}]}')])

    resolved = ResolvedModel("chat", FunctionModel(respond), {}, UsageLimits(), "test", prompted=True)
    m = incoming("hi", group_id=GROUP, user_id=ALICE, self_id=SELF, to_me=True)
    inv = invoke.Invocator(FakeQQ(self_id=SELF), m, CHAT, "chat", "", settings, GROUP)
    agent = inv._agent(resolved, tools=[], capabilities=[], instructions=p1, nonce="deadbe")  # pyright: ignore[reportPrivateUsage]
    await agent.run("hi", deps=run_ctx().deps)
    full = told[0]
    assert full.index(marker) < full.index(reply_format()) < full.index(nonce_note("deadbe"))

    ops = render(
        "ops_system",
        where=f"群「大厅群」（{g1}）",
        in_group=True,
        nonce="ops123",
        rules="",
    )
    assert "北京时间" not in ops.splitlines()[0]
    assert ops.index("## 输出") < ops.index("## 当前上下文") < ops.index("ops123")

    ops_prompt = ops_agent._prompt("查一下", None, None, "opsabc", "", now="2026-12-07 16:00 Monday")  # pyright: ignore[reportPrivateUsage]
    assert (
        ops_prompt
        == "<指令-opsabc>\n查一下\n</指令-opsabc>\n\n现在是 2026-12-07 16:00 Monday（北京时间），以这个时间为准。"
    )
