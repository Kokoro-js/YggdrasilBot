import re
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.support.qq import incoming
from tests.support.run import without_database
from yggdrasil.core.settings import ContextSettings, Settings
from yggdrasil.domain.chat import history as stored
from yggdrasil.domain.chat.history import MessageView
from yggdrasil.domain.chat.people import People, label, mentioned_ids, self_label
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Incoming, Message, Sender
from yggdrasil.qq.segments import Segment
from yggdrasil.runs.agent import context
from yggdrasil.runs.agent.deps import Handles

SELF = 1000000001
FRIEND = 1000000002
PEOPLE = People("耶梦加得", {FRIEND: "阿明"}, frozenset({SELF}))


def test_label_edge_cases() -> None:
    assert label("阿明", FRIEND) == "阿明(1000000002)"
    assert label(None, 12345) == "群友(12345)"
    assert label("  ", 12345) == "群友(12345)"
    assert label('小(明)（二）<b>"x"\n换行 名', 12345) == "小明二bx换行 名(12345)"
    assert self_label("耶梦加得") == "耶梦加得(你)"


def test_who() -> None:
    assert PEOPLE.who(FRIEND, "旧名片") == "阿明(1000000002)"
    assert PEOPLE.who(10001, "新人") == "新人(10001)"
    assert PEOPLE.who(10001) == "群友(10001)"
    assert PEOPLE.who(SELF, "bot 昵称") == "耶梦加得(你)"
    assert PEOPLE.who(99999, "冒充", is_self=True) == "耶梦加得(你)"


def test_mention_rewrite() -> None:
    text = f"@{SELF} 总结一下 @{FRIEND} 和 @10001 还有 @老名字 @全体成员 mail 1@12345.com"
    assert PEOPLE.mentions(text) == (
        "@耶梦加得(你) 总结一下 @阿明(1000000002) 和 @群友(10001) 还有 @老名字 @全体成员 mail 1@12345.com"
    )
    # already rendered labels are left alone, short numbers are not QQ mentions
    assert PEOPLE.mentions("@阿明(1000000002) @1234") == "@阿明(1000000002) @1234"
    assert mentioned_ids([f"@{FRIEND} hi @{SELF}", "@老名字"]) == {FRIEND, SELF}


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    without_database(monkeypatch, {FRIEND: "阿明"})


def _event(segs: list[Segment] | str, reply: Message | None = None, *, message_id: int = 1) -> Incoming:
    return incoming(
        segs, group_id=100, user_id=FRIEND, self_id=SELF, message_id=message_id, name="阿明", to_me=True, reply=reply
    )


def _forward(forward_id: str, title: str = "") -> dict[str, Any]:
    return {"type": "forward", "data": {"forward_id": forward_id, "title": title, "preview": [], "summary": ""}}


async def _context(
    event: Incoming, handler: str, words: str = "", settings: Settings | None = None
) -> context.BuiltContext:
    resolved = Resolved(handler, 1, "", (), "quoted_or_self", 0, False)
    return await context.build_context(
        event, resolved, settings or Settings(), self_id=SELF, bot_name="耶梦加得", request_text=words
    )


async def test_trigger_renders_self_mention(offline: None) -> None:
    event = _event([seg.mention(SELF), seg.text(" 总结一下")])
    ctx = await _context(event, "tldr")
    assert "@耶梦加得(你) 总结一下" in ctx.prompt
    assert str(SELF) not in ctx.prompt
    assert '发送者="阿明(1000000002)"' in ctx.prompt


@pytest.mark.parametrize("handler", ["chat", "tldr"])
async def test_a_quoted_card_brings_its_full_text(offline: None, monkeypatch: pytest.MonkeyPatch, handler: str) -> None:
    card = {"summary": "X 帖子卡片 @tristan：译文开头", "text": "原文：the whole post"}

    async def own_segments(*_: Any) -> list[dict[str, Any]]:
        return [{"type": "image", "data": {"card": card}}]

    monkeypatch.setattr(context, "_own_segments", own_segments)
    # QQ gives back a plain picture; what the card says is only in the segments stored when it was sent.
    quoted = Message(5, 100, Sender(SELF, "Yggdrasil"), 1760000000, [{"type": "image", "data": {}}])
    ctx = await _context(_event("这条在说什么", quoted), handler, "这条在说什么")
    assert "译文开头" in ctx.prompt
    assert "the whole post" in ctx.prompt


async def test_context_display_lists_only_the_recent_messages_the_prompt_kept(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2026, 10, 1, 4, 0, tzinfo=UTC)
    # Some messages span lines, so the cut can land inside one.
    recent = [
        MessageView(
            i, i, t0 + timedelta(minutes=i), FRIEND, "阿明", f"第{i}条{'\n续行' * (i % 3)}{'字' * 60}", None, False
        )
        for i in range(1, 41)
    ]

    async def recent_messages(*_: Any, **__: Any) -> list[MessageView]:
        return recent

    monkeypatch.setattr(stored, "recent_messages", recent_messages)
    settings = Settings(context=ContextSettings(max_context_chars=1000))
    ctx = await _context(_event("问个问题"), "chat", settings=settings)
    shown = [m.id for m in recent if f"] #{m.id} " in ctx.prompt]
    assert 1 not in shown
    assert shown[-1] == 40
    assert ctx.display is not None
    assert ctx.display.recent == shown


async def test_a_bare_tldr_gets_the_recent_chat_as_its_target(offline: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # The prod failure: a plain "tldr" right after someone posted a forward got no chat at all, so the model saw
    # nothing to summarize and stayed silent.
    t0 = datetime(2026, 10, 28, 16, 55, tzinfo=UTC)
    forward = MessageView(68950, 9, t0, 10001, "小红", "[合并转发]", None, False, [_forward("r")])

    async def recent_messages(*_: Any, **__: Any) -> list[MessageView]:
        return [forward]

    monkeypatch.setattr(stored, "recent_messages", recent_messages)
    bare = await _context(_event("tldr"), "tldr")
    assert "#68950 小红(10001): [合并转发] (fwd#1)" in bare.prompt
    assert "目标是「最近群聊」里请求之前的内容" in bare.prompt

    # "tldr <topic>" names its own target: no chat up front (it would slant the summary).
    worded = await _context(_event("tldr qemu microvm"), "tldr", "qemu microvm")
    assert "#68950" not in worded.prompt


@pytest.mark.parametrize(
    ("text", "request_block", "focus"),
    [
        # Prod review: the words after the link landed in 请求 with the plain-summary length, not as 关注点.
        (
            "https://example.com/post 这个方案和 nginx 比怎么样",
            "https://example.com/post (url#1)",
            "这个方案和 nginx 比怎么样",
        ),
        ("https://example.com/post 。", "https://example.com/post 。 (url#1)", None),
        ("这个靠谱吗", "这个靠谱吗", None),
    ],
)
async def test_words_after_a_link_in_a_tldr_are_its_focus(
    offline: None, text: str, request_block: str, focus: str | None
) -> None:
    ctx = await _context(_event(f"tldr {text}"), "tldr", text)

    def block(tag: str) -> str | None:
        found = re.search(rf"<{tag}-{ctx.nonce}[^>]*>\n(.*?)\n</{tag}-{ctx.nonce}>", ctx.prompt, re.DOTALL)
        return found.group(1) if found else None

    assert block("请求") == request_block
    assert block("关注点") == focus
    assert ("只回答关注点" in ctx.prompt) is (focus is not None)


async def test_a_quoted_reply_brings_the_message_it_replies_to(offline: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # The prod failure: "tldr" on a one-line remark that replies to a forward. Only the remark reached the prompt,
    # so the forward had no handle and the model could not open it.
    t0 = datetime(2026, 10, 30, 4, 0, tzinfo=UTC)
    remark_segs = [seg.reply(777), seg.text("否定与自我否定")]
    remark = MessageView(73120, 2, t0, FRIEND, "阿明", "否定与自我否定", 777, False, remark_segs)
    forward_segs = [_forward("res-1")]
    forward = MessageView(73117, 777, t0 - timedelta(minutes=6), 10001, "老王", "[合并转发]", None, False, forward_segs)
    rows = {2: remark, 777: forward}

    async def find_by_qq_id(_group_id: int, qq_message_id: int) -> MessageView | None:
        return rows.get(qq_message_id)

    monkeypatch.setattr(stored, "find_by_qq_id", find_by_qq_id)
    reply = Message(2, 100, Sender(FRIEND, "阿明"), int(t0.timestamp()), remark_segs)
    event = _event([seg.reply(2), seg.mention(SELF), seg.text(" tldr")], reply)
    ctx = await _context(event, "tldr")

    # The forward shows up with a handle the model can pass to expand_forward, and the quoted remark has a number.
    assert "#73117 老王(10001): [合并转发] (fwd#1)" in ctx.prompt
    assert ctx.prompt.index("#73117") < ctx.prompt.index("否定与自我否定")
    assert '编号="#73120"' in ctx.prompt
    assert ctx.handles.get("fwd#1") is not None
    assert ctx.focus == ["fwd#1"]
    assert ctx.display is not None
    assert [m.id for m in ctx.display.chain] == [73117]


async def test_recent_chat_shows_who_replies_to_what(offline: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # The prod failure: "呃呃" replied to the bot's forward, but the chat lines dropped the reply, so later the
    # model guessed from timing that it answered someone else.
    t0 = datetime(2026, 11, 4, 1, 14, tzinfo=UTC)
    fwd_segs = [_forward("res-1", "sudo-rs 不兼容")]
    answer = MessageView(86423, 501, t0, SELF, "耶梦加得", "[合并转发:sudo-rs 不兼容]", None, True, fwd_segs)
    aside = MessageView(86425, 502, t0 + timedelta(minutes=1), 10001, "小红", "看看", 300, False)
    react = MessageView(86426, 503, t0 + timedelta(minutes=1), 10002, "老王", "呃呃", 501, False)
    lost = MessageView(86427, 504, t0 + timedelta(minutes=2), 10001, "小红", "还在吗", 999, False)
    older = MessageView(86300, 300, t0 - timedelta(hours=2), 10002, "老王", "我的 landing page", None, False)
    looked_up: list[set[int]] = []

    async def recent_messages(*_: Any, **__: Any) -> list[MessageView]:
        return [answer, aside, react, lost]

    async def find_by_qq_ids(_group_id: int, ids: Any) -> dict[int, MessageView]:
        looked_up.append(set(ids))
        return {300: older}

    monkeypatch.setattr(stored, "recent_messages", recent_messages)
    monkeypatch.setattr(stored, "find_by_qq_ids", find_by_qq_ids)
    ctx = await _context(_event("问个问题"), "chat")
    assert "#86423 耶梦加得(你): [合并转发:sudo-rs 不兼容] (fwd#1)" in ctx.prompt
    assert "#86426 老王(10002) 回复 #86423 耶梦加得(你): 呃呃" in ctx.prompt
    assert "#86425 小红(10001) 回复 #86300 老王(10002): 看看" in ctx.prompt
    assert "#86427 小红(10001) 回复一条更早的消息: 还在吗" in ctx.prompt
    assert looked_up == [{300, 999}]  # the bot's forward was already in the window


async def test_a_follow_up_prompt_has_only_the_chat_since_the_answer(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2026, 11, 4, 1, 15, tzinfo=UTC)
    answer = MessageView(86427, 501, t0, SELF, "耶梦加得", "[合并转发:sudo-rs]", None, True)
    aside = MessageView(86428, 502, t0 + timedelta(seconds=10), 10001, "小红", "？", None, False)
    trigger_row = MessageView(86429, 7, t0 + timedelta(minutes=3), FRIEND, "阿明", "为什么", 501, False)
    later = MessageView(86430, 503, t0 + timedelta(minutes=4), 10001, "小红", "后来的话", None, False)
    asked: list[tuple[int | None, datetime]] = []

    async def messages_after(_group_id: int, after_id: int | None, since: datetime, **_: Any) -> list[MessageView]:
        asked.append((after_id, since))
        return [answer, aside, trigger_row, later]

    monkeypatch.setattr(stored, "messages_after", messages_after)
    handles = Handles()
    handles.add("forward", {"forward_id": "res-1"})
    handles.add("image", {"ref": "old.png"})
    image = {
        "type": "image",
        "data": {"ref": "new.png", "url": "https://example.com/new.png", "summary": "", "sticker": False, "sha1": ""},
    }
    reply = Message(501, 100, Sender(SELF, ""), int(t0.timestamp()), [])
    event = _event([seg.reply(501), seg.text("为什么"), image], reply, message_id=7)
    ctx = await context.build_followup_context(
        event,
        Settings(),
        self_id=SELF,
        bot_name="耶梦加得",
        request_text="为什么",
        handles=handles,
        nonce="ab12cd",
        answer_qq_id=501,
        seen_message_id=86426,
        since=t0,
        now="2026-11-04 09:18 Wednesday",
        recall=False,
    )
    assert asked == [(86426, t0)]
    # The answer is the model's own last turn already; the request comes on its own; later chat isn't in yet.
    assert "<中间的新增对话-ab12cd>" in ctx.prompt
    assert "#86428 小红(10001): ？" in ctx.prompt
    for absent in ("#86427", "#86429", "后来的话"):
        assert absent not in ctx.prompt
    assert '<请求-ab12cd 发送者="阿明(1000000002)">\n为什么 (img#2)' in ctx.prompt
    # What changed since the answer travels in this turn: the time, and whether this speaker may have it recalled.
    assert "现在是 2026-11-04 09:18 Wednesday" in ctx.prompt
    assert "只有当初提问的人和群主、群管理员能让你撤回它" in ctx.prompt
    assert ctx.focus == ["img#2"]  # the earlier run's handles keep their numbers
    assert ctx.handles.get("fwd#1") is not None
    assert ctx.display is not None
    assert ctx.display.recent == [86428]
