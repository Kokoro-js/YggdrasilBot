"""A reply to one of the bot's answers continues that answer's conversation (``pipeline.session``)."""

import random
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits
from sqlalchemy import delete, update

from tests.support.groups import fresh_group
from tests.support.models import prompt_of, streaming_model
from tests.support.qq import FakeQQ, incoming
from yggdrasil.agent.deps import Handles
from yggdrasil.agent.schema import BotReply
from yggdrasil.agent.skills import qq as qq_skill
from yggdrasil.db.models import Invocation, InvocationSession
from yggdrasil.db.session import get_session
from yggdrasil.llm.registry import Pinned, ResolvedModel
from yggdrasil.moderation.guard import Verdict
from yggdrasil.pipeline import invoke
from yggdrasil.pipeline import session as sessions
from yggdrasil.qq.model import Login, Message, Sender, Sent
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.settings import Settings
from yggdrasil.transcript import store as transcripts
from yggdrasil.transcript.capture import TranscriptRecorder, entries
from yggdrasil.transcript.notes import TraceNotes
from yggdrasil.transcript.schema import QQContextDisplay, QQMessage
from yggdrasil.triggers.index import Resolved

PNG = b"\x89PNG\r\n\x1a\n-fake-image"
PAGE = "正文" * 5000


def _answer(title: str) -> ToolCallPart:
    return ToolCallPart("final_result", {"mode": "forward", "title": title, "sections": [{"content": title}]})


def _agent(respond: Any, recorder: TranscriptRecorder, instructions: str) -> Agent[None, BotReply]:
    agent = Agent(FunctionModel(respond), output_type=BotReply, instructions=instructions, capabilities=[recorder])

    @agent.tool_plain
    async def read_url(url: str) -> str:
        return PAGE

    return agent


def _wire(messages: list[ModelMessage]) -> list[Any]:
    return ModelMessagesTypeAdapter.dump_python(messages, mode="json")


async def test_a_reply_resends_the_answers_run_unchanged() -> None:
    def first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(
                parts=[
                    ThinkingPart("先读原文", signature="sig", provider_name="anthropic"),
                    ToolCallPart("read_url", {"url": "https://a.example"}),
                ]
            )
        return ModelResponse(parts=[_answer("原文说了什么")])

    answer = await _agent(first, TranscriptRecorder(), "tldr 的规则").run(
        ["<请求-ab12cd>看看 img#1</请求-ab12cd>", "img#1：", BinaryContent(PNG, media_type="image/png")]
    )
    # What is kept goes through JSON, as it does through the database.
    kept = ModelMessagesTypeAdapter.validate_python(_wire(answer.all_messages()))

    seen: list[list[ModelMessage]] = []

    def second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[_answer("接着说")])

    recorder = TranscriptRecorder(prior=kept, continued_from="inv-1")
    notes = TraceNotes()
    notes.context = QQContextDisplay(trigger=QQMessage(user_id=10001))
    reply = await _agent(second, recorder, "tldr 的规则").run("<请求-ab12cd>为什么</请求-ab12cd>", message_history=kept)
    assert reply.output.title == "接着说"

    # Everything before the new turn is what the provider got last time (thinking, image and full tool result
    # included), so its prompt cache hits; the new request joins the request that closed the answer.
    sent = seen[0]
    assert _wire(sent[: len(kept) - 1]) == _wire(kept[:-1])
    assert sent[len(kept) - 1].parts[: len(kept[-1].parts)] == kept[-1].parts
    assert any(isinstance(p, ThinkingPart) and p.signature == "sig" for m in sent for p in m.parts)
    page = next(p for m in sent for p in m.parts if isinstance(p, ToolReturnPart) and p.tool_name == "read_url")
    assert page.content == PAGE
    assert isinstance(sent[-1], ModelRequest)
    assert sent[-1].instructions == "tldr 的规则"
    assert [p.content for p in sent[-1].parts if isinstance(p, UserPromptPart)] == ["<请求-ab12cd>为什么</请求-ab12cd>"]

    # The console shows this run's turns; the earlier ones belong to the earlier invocation.
    shown = entries(recorder, notes)
    assert [e.kind for e in shown] == ["event", "system", "user", "request", "assistant"]
    assert "inv-1" in (shown[0].text or "")
    assert shown[2].display == notes.context
    assert shown[2].parts[0].text == "<请求-ab12cd>为什么</请求-ab12cd>"  # pyright: ignore[reportAttributeAccessIssue]


def test_handles_carry_over_and_keep_counting() -> None:
    handles = Handles()
    handles.add("forward", {"forward_id": "res-1"})
    handles.add("image", {"ref": "a.png"})
    restored = Handles.load(handles.dump())
    fwd = restored.get("fwd#1")
    assert fwd is not None
    assert fwd.data == {"forward_id": "res-1"}
    assert restored.add("image", {"ref": "a.png"}) == "img#1"
    assert restored.add("image", {"ref": "b.png"}) == "img#2"


@pytest.mark.db
async def test_only_a_recent_delivered_answer_is_continued() -> None:
    group_id, answer = fresh_group(), random.randint(1, 2**31)
    messages = [ModelRequest(parts=[UserPromptPart("问题")]), ModelResponse(parts=[_answer("答案")])]
    handles = Handles()
    handles.add("forward", {"forward_id": "res-1"})
    setup = sessions.Setup("chat", "chat 的规则", ["read_url", "view_image"], sandbox=False, skills=["qq"])

    def answered(reply_qq_message_id: int, status: str) -> Invocation:
        return Invocation(
            group_id=group_id, user_id=10001, handler="chat", reply_qq_message_id=reply_qq_message_id, status=status
        )

    ok, held, stale = answered(answer, "ok"), answered(answer + 1, "review"), answered(answer + 2, "ok")
    async with get_session() as s:
        s.add_all([ok, held, stale])
    try:
        for inv in (ok, held, stale):
            await sessions.save(inv.id, setup, messages, handles, "ab12cd", 4242)
        async with get_session() as s:
            await s.execute(
                update(InvocationSession)
                .where(InvocationSession.invocation_id == stale.id)
                .values(created_at=datetime.now(UTC) - timedelta(hours=2))
            )
        found = await sessions.load(group_id, answer, timedelta(hours=1))
        assert found is not None
        assert (found.invocation_id, found.nonce, found.seen_message_id) == (ok.id, "ab12cd", 4242)
        assert found.setup == setup
        assert [type(m) for m in found.messages] == [ModelRequest, ModelResponse]
        assert found.handles.get("fwd#1") is not None
        assert await sessions.load(group_id, answer + 1, timedelta(hours=1)) is None  # held for review
        assert await sessions.load(group_id, answer + 2, timedelta(hours=1)) is None  # too old
        assert await sessions.load(group_id + 1, answer, timedelta(hours=1)) is None  # another group
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.group_id == group_id))


@pytest.mark.db
async def test_a_reply_to_a_tldr_answer_goes_on_as_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    group_id, bot, alice = fresh_group(), 10002, 20001
    summary, answer = random.randint(1, 2**30), random.randint(2**30, 2**31)
    settings = Settings.model_validate(
        {"moderation": {"enabled": False}, "privacy": {"capture_llm_content": True}, "tools": {"skills": ["qq"]}}
    )
    asked: list[tuple[str, Pinned | None]] = []
    requests: list[tuple[list[ModelMessage], AgentInfo]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append((messages, info))
        return ModelResponse(parts=[_answer("答复")])

    def chat_model(task: str, *, pinned: Pinned | None = None) -> ResolvedModel:
        asked.append((task, pinned))
        return ResolvedModel(task, streaming_model(respond), {}, UsageLimits(), "test")

    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    async def react(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(invoke, "chat_model", chat_model)
    monkeypatch.setattr(invoke, "pins", lambda _task: True)
    monkeypatch.setattr(invoke, "moderate", moderate)
    monkeypatch.setattr(invoke, "react", react)

    async def reply_to(replied: int, sent: int, words: str) -> str:
        """Alice replies ``words`` to the bot's message ``replied``; the answer goes out as message ``sent``."""
        qq = FakeQQ({"login": Login(bot, "Yggdrasil"), "send_forward": Sent(sent, "res")}, self_id=bot)
        quoted = Message(replied, group_id, Sender(bot, "Yggdrasil"), 1760000000, [text_seg("总结")])
        m = incoming(
            words, group_id=group_id, user_id=alice, self_id=bot, message_id=sent + 1, to_me=True, reply=quoted
        )
        resolved = Resolved("chat", 2, "", (), "quoted_or_self", 0, False)
        return await invoke.Invocator(qq, m, resolved, "chat", words, settings, group_id).run()

    tldr = Invocation(group_id=group_id, user_id=alice, handler="tldr", reply_qq_message_id=summary, status="ok")
    async with get_session() as s:
        s.add(tldr)
    try:
        kept = [ModelRequest(parts=[UserPromptPart("总结一下")]), ModelResponse(parts=[_answer("总结")])]
        was = sessions.Setup("tldr", "tldr 的规则", ["read_url", "recent_chat"], sandbox=False)
        await sessions.save(tldr.id, was, kept, Handles(), "ab12cd", None)

        assert await reply_to(summary, answer, "你现在什么状态") == "ok"
        declared = {"read_url", "recent_chat", "recall_message", "record_feedback"}
        base = Pinned(frozenset(declared), sessions.SWITCH_MARK)
        assert asked == [("tldr", base)]  # the tldr route, told what the tldr run had declared
        messages, info = requests[0]
        offered = {tool.name for tool in info.function_tools}
        assert offered >= {"read_url", "recent_chat", "recall_message", "get_profile", "bot_status"}
        assert "load_capability" not in offered  # the qq skill is at hand: nothing to load
        assert (info.instructions or "").startswith("tldr 的规则")  # what stays in front is unchanged
        told = prompt_of(messages)  # a model without system messages gets the note as tagged user text
        assert told.count(sessions.SWITCH_MARK) == 1
        assert "专业答疑助手" in told  # the chat instructions
        assert qq_skill.INSTRUCTIONS in told
        assert [type(m) for m in messages[:2]] == [ModelRequest, ModelResponse]  # the summary's run, as it was

        found = await sessions.load(group_id, answer, timedelta(hours=1))
        assert found is not None
        assert found.switched
        assert found.setup == sessions.Setup("tldr", "tldr 的规则", ["read_url", "recent_chat"], False, ["qq"])
        shown = await transcripts.for_invocation(found.invocation_id)  # the console shows what it was told
        assert shown is not None
        system = [entry["parts"][0]["text"] for entry in shown.entries if entry["kind"] == "system"]
        assert sum(text.startswith(sessions.SWITCH_MARK) for text in system) == 1

        # A reply to that answer is the same conversation: the same tools, and the note is not said again.
        assert await reply_to(answer, answer + 10, "详细说说") == "ok"
        assert asked[1] == ("tldr", base)
        messages, info = requests[1]
        assert {tool.name for tool in info.function_tools} == offered
        assert prompt_of(messages).count(sessions.SWITCH_MARK) == 1
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.group_id == group_id))
