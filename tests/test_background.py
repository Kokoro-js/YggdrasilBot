"""A group's earlier chat stays out of requests after ``/clear`` and in replies to a refused request
(``agent.background``)."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import ModuleType
from typing import Any

import pytest
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.models.function import AgentInfo

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.plugin import load_plugin
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports
from tests.support.triggers import rule
from yggdrasil.core.db.models import Invocation, Message, Topic
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import GroupInfo, Snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.domain.triggers.commands import COMMANDS
from yggdrasil.qq.model import Login, QQError, Sender
from yggdrasil.qq.model import Message as QQMessage
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.runs.agent import background
from yggdrasil.runs.agent.deps import Handles
from yggdrasil.runs.agent.tools import history
from yggdrasil.runs.pipeline import invoke
from yggdrasil.runs.pipeline import session as sessions

SELF, ALICE, BOB = 10001, 20001, 20002
SETTINGS = Settings.model_validate({"moderation": {"enabled": False}, "privacy": {"capture_llm_content": True}})
[CLEAR] = COMMANDS["context.clear"].rules


@pytest.mark.usefixtures("recorded")
@pytest.mark.parametrize(
    ("said", "to_me", "asked"),
    [
        ("/clear", True, None),
        ("ygg /clear", False, None),
        ("/clear 这个怎么做\n第二行", True, "这个怎么做\n第二行"),
        ("ygg /CLEAR问题", False, "问题"),
    ],
)
async def test_the_command_cuts_the_chat_off_and_answers_what_follows_it(
    snapshot: Callable[..., Snapshot], monkeypatch: pytest.MonkeyPatch, said: str, to_me: bool, asked: str | None
) -> None:
    group = fresh_group()
    plugin: ModuleType = load_plugin()
    rules = (
        rule(1, "context.clear", CLEAR["match_type"], tuple(CLEAR["patterns"]), require_mention=True, priority=5),
        rule(2, "chat", "mention"),
    )
    persona = {"persona": {"name": "Yggdrasil", "aliases": ["ygg"]}}
    snapshot(groups={group: GroupInfo(group, "g", True, persona)}, triggers=rules)
    runs: list[tuple[str, str, datetime | None]] = []

    async def run(_qq: Any, m: Any, _resolved: Any, handler: str, request: str) -> None:
        runs.append((handler, request, await background.since(m.group_id)))  # cut off before the request is answered

    monkeypatch.setattr(invoke, "run", run)
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil"), "member": QQError("no member info")}, self_id=SELF)
    m = incoming(said, group_id=group, user_id=ALICE, self_id=SELF, to_me=to_me)

    resolved = await plugin.dispatch(qq, m)
    assert resolved is not None
    await plugin.HANDLERS[resolved.handler](qq, m, resolved)

    at = datetime.fromtimestamp(m.time, UTC)
    assert await background.since(group) == at
    assert await background.since(fresh_group()) is None
    assert runs == ([] if asked is None else [("chat", asked, at)])
    assert len(qq.called("send")) == (1 if asked is None else 0)


@pytest.mark.parametrize("said", ["/clearance 是什么意思", "看看 https://example.com/clear", "怎么用 ygg /clear"])
async def test_other_words_are_no_command(snapshot: Callable[..., Snapshot], said: str) -> None:
    from yggdrasil.domain.triggers.index import MatchInput, TriggerIndex

    clear = rule(1, "context.clear", CLEAR["match_type"], tuple(CLEAR["patterns"]), require_mention=True)
    index = TriggerIndex(snapshot(triggers=(clear, rule(2, "chat", "mention"))))
    hit = index.match(MatchInput("group", 1, said, to_me=True, replied_to_bot=False, role="member"))
    # One word may stand before the command (the bot's name), so 「怎么用 ygg /clear」 is a question.
    assert hit is not None
    assert hit.handler == "chat"


def _row(group: int, qq_id: int, user: int, text: str, at: datetime, reply_to: int | None = None) -> Message:
    return Message(
        group_id=group,
        user_id=user,
        qq_message_id=qq_id,
        sender_name=f"群友{user}",
        sent_at=at,
        plain_text=text,
        segments=[text_seg(text)],
        reply_to_qq_id=reply_to,
        is_self=user == SELF,
    )


def _topic(group: int, title: str, start: datetime) -> Topic:
    return Topic(group_id=group, title=title, summary="……", start_at=start, end_at=start, first_msg_id=1, last_msg_id=1)


@pytest.mark.db
async def test_after_a_cut_only_newer_chat_goes_with_a_request() -> None:
    group, now = fresh_group(), datetime.now(UTC).replace(microsecond=0)
    old_answer = 5001
    old = Invocation(
        group_id=group,
        user_id=ALICE,
        handler="chat",
        reply_qq_message_id=old_answer,
        status="ok",
        created_at=now - timedelta(minutes=6),
    )
    async with get_session() as s:
        s.add_all(
            [
                _row(group, 1, BOB, "脏东西", now - timedelta(minutes=5)),
                _row(group, 2, BOB, "新的一句", now - timedelta(minutes=1)),
                _topic(group, "旧话题", now - timedelta(minutes=5)),
                _topic(group, "新话题", now - timedelta(minutes=1)),
                old,
            ]
        )
    kept: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("最近群聊：脏东西")]),
        ModelResponse(parts=[answer()]),
    ]
    await sessions.save(old.id, sessions.Setup("chat", "规则", [], sandbox=False), kept, Handles(), "ab12cd", None)

    async def ask(script: Script, reply: QQMessage | None = None) -> str:
        qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
        m = incoming(
            "问题",
            group_id=group,
            user_id=ALICE,
            self_id=SELF,
            message_id=900,
            to_me=True,
            reply=reply,
            time=int(now.timestamp()),
        )
        ports = quiet_ports(script, rows=True)
        return await invoke.Invocator(qq, m, CHAT, "chat", "问题", SETTINGS, group, ports=ports).run()

    before = Script(answer())
    assert await ask(before) == "ok"
    assert all(words in before.prompts[0] for words in ("脏东西", "新的一句", "旧话题", "新话题"))

    await background.cut(group, int((now - timedelta(minutes=2)).timestamp()))
    after = Script(answer())
    assert await ask(after) == "ok"
    assert "新的一句" in after.prompts[0]
    assert "新话题" in after.prompts[0]
    assert "脏东西" not in after.prompts[0]
    assert "旧话题" not in after.prompts[0]
    # Code in the workspace and tldr runs can ask for the chat: not for what was cut off either.
    for since in (None, now - timedelta(minutes=2)):
        recent = str(await history.recent_chat(run_ctx(group_id=group, self_id=SELF, chat_since=since), minutes=60))
        assert "新的一句" in recent
        assert "脏东西" not in recent

    # The conversation of an answer from before holds the old chat: a reply to it starts over, with what it quotes.
    replied = Script(answer())
    quoted = QQMessage(old_answer, group, Sender(SELF, "Yggdrasil"), 1760000000, [text_seg("以前的回答")])
    assert await ask(replied, quoted) == "ok"
    assert "以前的回答" in replied.prompts[0]
    assert not any("脏东西" in str(m) for m in replied.seen[0])


@pytest.mark.db
@pytest.mark.parametrize("notice", [True, False])
async def test_a_reply_to_a_refused_request_goes_without_the_chat(notice: bool) -> None:
    group, now = fresh_group(), datetime.now(UTC).replace(microsecond=0)
    async with get_session() as s:
        s.add_all(
            [
                _row(group, 1, BOB, "脏东西", now - timedelta(minutes=5)),
                _row(group, 2, BOB, "被问到的原文", now - timedelta(minutes=4)),
                _row(group, 3, ALICE, "这段什么意思", now - timedelta(minutes=1), reply_to=2),
                _topic(group, "旧话题", now - timedelta(minutes=5)),
            ]
        )
    settings = SETTINGS.model_copy(
        update={"interaction": SETTINGS.interaction.model_copy(update={"refusal_notice": notice})}
    )

    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ContentFilterError("Content filter triggered. Finish reason: 'refusal'")

    async def ask(model: Any, message_id: int, words: str, at: datetime, reply: QQMessage) -> tuple[str, FakeQQ]:
        qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
        m = incoming(
            words,
            group_id=group,
            user_id=ALICE,
            self_id=SELF,
            message_id=message_id,
            to_me=True,
            reply=reply,
            time=int(at.timestamp()),
        )
        run = invoke.Invocator(qq, m, CHAT, "chat", words, settings, group, ports=quiet_ports(model, rows=True))
        return await run.run(), qq

    original = QQMessage(2, group, Sender(BOB, "群友"), 1760000000, [text_seg("被问到的原文")])
    status, qq = await ask(refuse, 3, "这段什么意思", now - timedelta(minutes=1), original)
    assert status == "failed"
    sent = qq.called("send")
    assert len(sent) == (1 if notice else 0)

    if notice:
        replied = QQMessage(qq._next_id, group, Sender(SELF, "Yggdrasil"), 1760000000, sent[0]["segments"])
    else:
        replied = QQMessage(3, group, Sender(ALICE, "群友"), 1760000000, [text_seg("这段什么意思")])
    retried = Script(answer())
    status, _ = await ask(retried, 4, "再试一次", datetime.now(UTC) + timedelta(seconds=5), replied)
    assert status == "ok"
    prompt = retried.prompts[0]
    assert "这段什么意思" in prompt  # the request that got no answer
    assert "被问到的原文" in prompt  # what it was about
    assert "再试一次" in prompt
    assert "模型拒绝了" not in prompt
    assert "脏东西" not in prompt
    assert "旧话题" not in prompt
    assert await background.since(group) is None  # other requests keep the chat
