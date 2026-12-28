"""Defaults written on first start. Everything here is editable from the dashboard afterwards."""

from sqlalchemy import func, select

from yggdrasil.core.log import LOGGER
from yggdrasil.db.models import CommandTrigger, SettingsDoc
from yggdrasil.db.session import get_session

DEFAULT_TRIGGERS: list[dict] = [
    # tldr: prefix keyword, target = quoted message (or the message itself)
    {
        "handler": "tldr",
        "match_type": "keyword_prefix",
        "patterns": ["tldr", "太长不看", "总结一下"],
        "priority": 10,
        "note": "回复一条消息并发送 tldr",
    },
    # "xgg <X link>", or "xgg" as a reply to a message with one
    {
        "handler": "xcard",
        "match_type": "regex",
        "patterns": [r"^xgg(?![A-Za-z0-9_])"],
        "priority": 10,
        "note": "xgg <X 帖子链接>：翻译成中文卡片",
    },
    # privacy (require @ / name so normal chatter doesn't trigger them)
    {
        "handler": "privacy.optout",
        "match_type": "keyword_exact",
        "patterns": ["不要记我"],
        "require_mention": True,
        "priority": 5,
    },
    {
        "handler": "privacy.optin",
        "match_type": "keyword_exact",
        "patterns": ["记得我"],
        "require_mention": True,
        "priority": 5,
    },
    {
        "handler": "privacy.forget",
        "match_type": "keyword_exact",
        "patterns": ["忘记我"],
        "require_mention": True,
        "priority": 5,
    },
    # "@bot /clear" or "<name> /clear", alone or followed by a request
    {
        "handler": "context.clear",
        "match_type": "regex",
        "patterns": [r"^(?:[^\s/]+\s*)?/clear(?![A-Za-z0-9_])"],
        "require_mention": True,
        "priority": 5,
        "note": "@bot /clear [请求]：不再带上此前的群聊",
    },
    # chat: @bot, reply to bot, or the bot's name in the text
    # (a superuser's private messages reach these too: ``triggers.index``)
    {"handler": "chat", "match_type": "mention", "patterns": [], "priority": 100},
    {"handler": "chat", "match_type": "reply_to_bot", "patterns": [], "priority": 100},
    {"handler": "chat", "match_type": "name_mention", "patterns": [], "priority": 110},
    # admin commands in private chat (superusers only)
    {
        "handler": "admin.review",
        "scope": "private",
        "match_type": "keyword_prefix",
        "patterns": ["通过"],
        "arg_template": "approve {rest}",
        "allowed_roles": ["superuser"],
        "priority": 5,
    },
    {
        "handler": "admin.review",
        "scope": "private",
        "match_type": "keyword_prefix",
        "patterns": ["拒绝"],
        "arg_template": "reject {rest}",
        "allowed_roles": ["superuser"],
        "priority": 5,
    },
    {
        "handler": "admin.review",
        "scope": "private",
        "match_type": "keyword_prefix",
        "patterns": ["改"],
        "arg_template": "edit {rest}",
        "allowed_roles": ["superuser"],
        "priority": 5,
    },
    {
        "handler": "admin.status",
        "scope": "private",
        "match_type": "keyword_exact",
        "patterns": ["状态", "status"],
        "allowed_roles": ["superuser"],
        "priority": 5,
    },
    # Natural-language admin operations: "@bot ops <instruction>" in a group, "ops <instruction>" in private.
    {
        "handler": "admin.ops",
        "match_type": "regex",
        "patterns": [r"^(?i:ops)(?![A-Za-z0-9_])"],
        "require_mention": True,
        "allowed_roles": ["superuser"],
        "priority": 5,
        "note": "超级管理员：@bot ops <指令>（私聊直接 ops <指令>），自然语言查询和修改配置",
    },
]


async def seed_defaults() -> None:
    async with get_session() as session:
        if not await session.scalar(select(func.count()).select_from(CommandTrigger)):
            for t in DEFAULT_TRIGGERS:
                session.add(CommandTrigger(**t))
            LOGGER.info("seeded {} default command triggers", len(DEFAULT_TRIGGERS))
        if await session.get(SettingsDoc, "global") is None:
            session.add(SettingsDoc(key="global", value={}))
