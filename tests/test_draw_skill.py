"""The ``draw`` skill: a chat run offers its picture tools (``render_*``, ``generate_image``) on demand, and a model
that answers in text is told the reply's shape by us (``agent.schema.reply_format``)."""

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.models import Respond
from tests.support.qq import FakeQQ
from tests.support.run import Script, resolved_model
from yggdrasil.agent.budget import ToolBudget
from yggdrasil.agent.deps import Deps
from yggdrasil.agent.skills import draw, skills_for
from yggdrasil.agent.tools import tools_for
from yggdrasil.execution.runner import RunExecutor
from yggdrasil.ops import agent as ops_agent
from yggdrasil.pipeline import plan
from yggdrasil.pipeline.prompt import instructions, nonce_note
from yggdrasil.pipeline.reply import build_reply_agent
from yggdrasil.prompts import render
from yggdrasil.runtime import GroupInfo
from yggdrasil.schema import BotReply, Section, SourceRef, reply_format
from yggdrasil.settings import Settings

RENDER = ["render_mermaid", "render_markdown", "render_html"]
DONE = ToolCallPart("final_result", {"mode": "done"})


async def _run(script: Script, handler: str, enabled: list[str]) -> None:
    """A ``handler`` run in a group with these tools on."""
    settings = Settings.model_validate({"tools": {"enabled": enabled, "schedule": False}})
    shape = plan.shape(handler, settings, 1, superuser=False, session=None, suite=lambda _: False, pins=lambda _: False)
    agent = Agent(
        FunctionModel(script),
        output_type=BotReply,
        deps_type=Deps,
        tools=tools_for(shape.upfront),
        capabilities=skills_for(shape.skills, shape.drawing),
    )
    await agent.run("问个问题", deps=run_ctx().deps)


async def test_chat_offers_the_picture_tools_only_after_the_model_loads_them() -> None:
    script = Script(ToolCallPart("load_capability", {"id": "draw"}), DONE)
    await _run(script, "chat", ["read_url", *RENDER, "generate_image"])

    assert script.tools[0].keys() == {"read_url", "load_capability"}
    assert draw.GENERATE_DESCRIPTION in script.instructions[0]  # the catalog line says what loading it is for
    assert script.tools[1].keys() >= {*RENDER, "generate_image"}
    assert "render_markdown" in script.prompts[1]
    assert "generate_image" in script.prompts[1]


async def test_the_skill_says_nothing_about_a_tool_the_group_has_off() -> None:
    script = Script(ToolCallPart("load_capability", {"id": "draw"}), DONE)
    await _run(script, "chat", ["read_url", *RENDER])

    assert draw.GENERATE_DESCRIPTION not in script.instructions[0]
    assert "generate_image" not in script.tools[1]
    assert "generate_image" not in script.prompts[1]


async def test_a_chat_run_without_picture_tools_and_a_tldr_run_have_no_skill() -> None:
    plain = Script(DONE)
    await _run(plain, "chat", ["read_url"])
    assert plain.tools[0].keys() == {"read_url"}

    tldr = Script(DONE)
    await _run(tldr, "tldr", ["read_url", *RENDER])
    assert tldr.tools[0].keys() == {"read_url", *RENDER}  # at hand, as before


def test_the_reply_shape_names_every_field_of_the_reply() -> None:
    shape = reply_format()
    for model in (BotReply, Section, SourceRef):
        for name in model.model_fields:
            assert f'"{name}"' in shape, name


def _in_text(respond: Respond) -> Agent[Deps, BotReply]:
    """The chat agent of a route whose model answers in text."""
    executor = RunExecutor(FakeQQ(), "chat", Settings(), 1, user_id=2, trigger_message_id=3)
    budget = ToolBudget(requests=5, tool_calls=5)
    model = resolved_model(FunctionModel(respond), prompted=True)
    return build_reply_agent(executor, model, budget=budget, tools=[], capabilities=[], instructions="规则")


async def test_a_model_that_answers_in_text_is_told_the_shape_and_its_json_becomes_the_reply() -> None:
    told: list[str] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        told.append(info.instructions or "")
        return ModelResponse(parts=[TextPart('{"mode": "plain", "sections": [{"content": "四"}]}')])

    result = await _in_text(respond).run("2+2", deps=run_ctx().deps)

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

    result = await _in_text(respond).run("2+2", deps=run_ctx().deps)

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

    executor = RunExecutor(FakeQQ(), "chat", settings, g1, user_id=2, trigger_message_id=3)
    budget = ToolBudget(requests=5, tool_calls=5)
    model = resolved_model(FunctionModel(respond), prompted=True)
    agent = build_reply_agent(
        executor, model, budget=budget, tools=[], capabilities=[], instructions=p1, nonce="deadbe"
    )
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

    ops_prompt = ops_agent._prompt("查一下", None, "", None, "opsabc", "", now="2026-12-07 16:00 Monday")  # pyright: ignore[reportPrivateUsage]
    assert (
        ops_prompt
        == "<指令-opsabc>\n查一下\n</指令-opsabc>\n\n现在是 2026-12-07 16:00 Monday（北京时间），以这个时间为准。"
    )
