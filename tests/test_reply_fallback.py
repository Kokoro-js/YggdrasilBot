"""Tests for reply context fallback (DB lookup when adapter missed ``event.reply``, and explicit notice when the
quoted message is missing from both QQ and the database)."""

from datetime import UTC, datetime
from typing import Any

import pytest

from yggdrasil.core.settings import Settings
from yggdrasil.domain.chat import history
from yggdrasil.domain.chat.people import People
from yggdrasil.domain.memory import search
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Incoming, Message, Sender
from yggdrasil.runs.agent import context as ctx_mod
from yggdrasil.runs.agent.context import build_context, quoted_message

GROUP, SELF, ALICE, BOB = 172980117, 1334979673, 3532621505, 255622482
CHAT = Resolved("chat", 0, "", (), "quoted_or_self", 0, False)
TLDR = Resolved("tldr", 0, "", (), "quoted_or_self", 0, False)


def _reply_incoming(
    *,
    reply_seq: int = 902324,
    text: str = "这两张图是什么梗",
    reply_stub: Message | None = None,
) -> Incoming:
    return Incoming(
        message_id=902326,
        group_id=GROUP,
        sender=Sender(ALICE, "打酱油的λ³"),
        time=1797487462,
        segments=[seg.reply(reply_seq), seg.mention(SELF), seg.text(f" {text}")],
        seq=902326,
        self_id=SELF,
        text=text,
        to_me=True,
        reply=None,
        reply_stub=reply_stub,
        protocol="milky",
    )


async def test_quoted_message_falls_back_to_db_when_adapter_reply_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = history.MessageView(
        id=10025,
        qq_message_id=902246,
        user_id=BOB,
        sender_name="MODcraft",
        text="[图片]",
        sent_at=datetime(2026, 12, 17, 4, 3, 54, tzinfo=UTC),
        is_self=False,
        segments=[{"type": "image", "data": {"ref": "img-ref-1", "url": "https://example.com/a.png"}}],
        reply_to_qq_id=None,
    )

    async def _find_by_qq_id(group_id: int, qq_id: int) -> history.MessageView | None:
        return stored if (group_id, qq_id) == (GROUP, 902246) else None

    monkeypatch.setattr(history, "find_by_qq_id", _find_by_qq_id)

    msg = _reply_incoming(reply_seq=902246, text="再看一下")
    quoted = await quoted_message(msg, SELF)

    assert quoted is not None
    assert quoted.qq_message_id == 902246
    assert quoted.user_id == BOB
    assert quoted.sender_name == "MODcraft"
    assert quoted.segments == stored.segments


async def test_build_context_surfaces_missing_quote_notice_with_stub_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _none_by_qq_id(group_id: int, qq_id: int) -> history.MessageView | None:
        return None

    async def _empty_recent(*args: Any, **kwargs: Any) -> list[history.MessageView]:
        return []

    async def _empty_dict(*args: Any, **kwargs: Any) -> dict[Any, Any]:
        return {}

    async def _empty_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def _people(*args: Any, **kwargs: Any) -> People:
        return People("尤克特拉希尔", self_ids=frozenset({SELF}))

    monkeypatch.setattr(history, "find_by_qq_id", _none_by_qq_id)
    monkeypatch.setattr(history, "recent_messages", _empty_recent)
    monkeypatch.setattr(search, "profiles", _empty_dict)
    monkeypatch.setattr(search, "open_topics", _empty_list)
    monkeypatch.setattr(search, "glossary_terms", _empty_list)
    monkeypatch.setattr(ctx_mod, "resolve", _people)

    stub = Message(
        message_id=902233,
        group_id=GROUP,
        sender=Sender(BOB, "路过的Optimus"),
        time=1797479748,
        segments=[seg.text("[图片]")],
        seq=902233,
    )
    msg = _reply_incoming(reply_seq=902233, text="这两张图是什么梗", reply_stub=stub)
    ctx = await build_context(
        msg,
        CHAT,
        Settings(),
        self_id=SELF,
        bot_name="尤克特拉希尔",
        request_text="这两张图是什么梗",
        now="2026-12-17 14:04 Thursday",
    )

    assert f"<被引用的消息-{ctx.nonce}" in ctx.prompt
    assert f"路过的Optimus({BOB})" in ctx.prompt
    assert "引用预览：[图片]" in ctx.prompt
    assert "未能获取该被引用消息的原始内容" in ctx.prompt
    assert "不要把「最近群聊」里其他更早的消息或图片当成这条被引用消息来猜" in ctx.prompt


async def test_tldr_reply_to_unreceived_message_does_not_fall_back_to_bare_tldr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recent_called = False

    async def _none_by_qq_id(group_id: int, qq_id: int) -> history.MessageView | None:
        return None

    async def _spy_recent(*args: Any, **kwargs: Any) -> list[history.MessageView]:
        nonlocal recent_called
        recent_called = True
        return []

    async def _empty_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def _people(*args: Any, **kwargs: Any) -> People:
        return People("尤克特拉希尔", self_ids=frozenset({SELF}))

    monkeypatch.setattr(history, "find_by_qq_id", _none_by_qq_id)
    monkeypatch.setattr(history, "recent_messages", _spy_recent)
    monkeypatch.setattr(search, "glossary_terms", _empty_list)
    monkeypatch.setattr(ctx_mod, "resolve", _people)

    msg = _reply_incoming(reply_seq=902324, text="tldr")
    ctx = await build_context(
        msg,
        TLDR,
        Settings(),
        self_id=SELF,
        bot_name="尤克特拉希尔",
        request_text="",
        now="2026-12-17 14:04 Thursday",
    )

    assert recent_called is False
    assert f"<被引用的消息-{ctx.nonce}>" in ctx.prompt
    assert "未能获取该被引用消息的原始内容" in ctx.prompt
