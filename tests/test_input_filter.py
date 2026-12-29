"""The input filter: a request with a line that matches a pattern, or that quotes one, is refused before any model
reads it."""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai.messages import ToolCallPart

from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports, without_database
from yggdrasil.core import runtime
from yggdrasil.core.settings import Settings
from yggdrasil.domain.delivery import private
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.runs.ops import agent as ops_agent
from yggdrasil.runs.pipeline import invoke

OWNER, BOT = 48301, 10002
REFUSED = "这次请求触发了过滤，拒绝回答"


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot(superusers=frozenset({OWNER}))
    without_database(monkeypatch)


def _qq() -> FakeQQ:
    return FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)


def _says(words: str, quoted: Message | None = None) -> Any:
    return incoming(words, group_id=None, user_id=OWNER, self_id=BOT, message_id=501, to_me=True, reply=quoted)


def _texts(qq: FakeQQ) -> list[str]:
    return [
        "".join(str(s["data"].get("text", "")) for s in call["segments"] if s["type"] == "text")
        for call in qq.called("send")
    ]


async def _chat(
    qq: FakeQQ, script: Script, words: str, quoted: Message | None = None, **input_filter: Any
) -> tuple[str, list[dict[str, Any]]]:
    """The status of a chat run with moderation off, and what was recorded of its end."""
    ended: list[dict[str, Any]] = []

    async def finish_row(_id: Any, status: str, error: str | None, *_a: Any, **extra: Any) -> None:
        ended.append({"status": status, "error": error, **extra})

    settings = Settings.model_validate({"moderation": {"enabled": False}, "input_filter": input_filter})
    ports = quiet_ports(script, finish_row=finish_row)
    run = invoke.Invocator(qq, _says(words, quoted), CHAT, "chat", words, settings, None, "superuser", ports=ports)
    return await run.run(), ended


@pytest.mark.parametrize(("detail", "told"), [("", f"{REFUSED}。"), ("别聊这个", f"{REFUSED}：别聊这个")])
async def test_a_matching_request_is_refused_without_asking_the_model(detail: str, told: str) -> None:
    qq, script = _qq(), Script(answer("plain"))
    status, ended = await _chat(qq, script, "第一行\nSecret 12 号", patterns=[r"^secret \d{1,3}"], detail=detail)
    assert status == "blocked_input"
    assert script.seen == []
    assert _texts(qq) == [told]  # neither the pattern nor the line is told
    assert ended[0]["error"] == "命中的行：Secret 12 号"
    assert ended[0]["input_verdict"]["categories"] == [r"^secret \d{1,3}"]


@pytest.mark.parametrize("sender", [OWNER, BOT])
async def test_a_line_of_the_quoted_message_counts_too(sender: int) -> None:
    quoted = Message(400, None, Sender(sender, "某人"), 1759999000, [text_seg("第一行\n暗号甲")])
    qq, script = _qq(), Script(answer("plain"))
    assert (await _chat(qq, script, "在吗", quoted, patterns=["^暗号甲"]))[0] == "blocked_input"
    assert script.seen == []


async def test_the_chat_around_the_request_does_not_count() -> None:
    await private.keep(OWNER, "之前说过暗号甲", is_self=False, message_id=400)
    qq, script = _qq(), Script(answer("plain", "在"))
    assert (await _chat(qq, script, "在吗", patterns=["暗号甲"]))[0] == "ok"
    assert "暗号甲" in script.prompts[0]


@pytest.mark.parametrize(
    "input_filter", [{"patterns": ["第一行.*第二行"]}, {"patterns": ["第一行"], "enabled": False}, {}]
)
async def test_other_requests_are_answered(input_filter: dict[str, Any]) -> None:
    qq = _qq()
    assert (await _chat(qq, Script(answer("plain", "好")), "第一行\n第二行", **input_filter))[0] == "ok"
    assert _texts(qq) == ["好"]


async def test_ops_instructions_are_not_filtered(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({OWNER}), global_settings_doc={"input_filter": {"patterns": ["过滤"]}})
    script = Script(ToolCallPart("final_result", {"mode": "reply", "text": "删掉了"}))
    assert await ops_agent.run_ops(_qq(), _says("ops 删掉过滤"), "删掉过滤", ports=quiet_ports(script)) == "reply"
