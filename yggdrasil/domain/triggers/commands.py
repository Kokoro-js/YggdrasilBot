"""The commands a trigger rule can start: what the console says about each, and the rules written for it on the first
start (editable from then on). What runs is ``bot.commands``."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Command:
    about: str
    rules: tuple[dict[str, Any], ...] = ()
    private: bool = False  # in a private chat its global rules count too


COMMANDS: dict[str, Command] = {
    "tldr": Command(
        "关键词解释和 TL;DR",
        (
            {
                "match_type": "keyword_prefix",
                "patterns": ["tldr", "太长不看", "总结一下"],
                "priority": 10,
                "note": "回复一条消息并发送 tldr",
            },
        ),
    ),
    "linkcard": Command(
        "把 X、微博、小红书、B 站视频、Reddit、YouTube 的链接做成中文卡片图片发出来",
        (
            {
                "match_type": "regex",
                "patterns": ["^xgg(?![A-Za-z0-9_])"],
                "priority": 10,
                "note": "xgg <链接>：X、微博、小红书、B 站视频、Reddit、YouTube 做成中文卡片",
            },
        ),
    ),
    "privacy.optout": Command(
        "不要记我",
        ({"match_type": "keyword_exact", "patterns": ["不要记我"], "require_mention": True, "priority": 5},),
        private=True,
    ),
    "privacy.optin": Command(
        "记得我",
        ({"match_type": "keyword_exact", "patterns": ["记得我"], "require_mention": True, "priority": 5},),
        private=True,
    ),
    "privacy.forget": Command(
        "忘记我",
        ({"match_type": "keyword_exact", "patterns": ["忘记我"], "require_mention": True, "priority": 5},),
        private=True,
    ),
    "context.clear": Command(
        "/clear：之后的回答不再带上此前的群聊，后面跟着的话当作请求回答",
        (
            {
                "match_type": "regex",
                "patterns": [r"^(?:[^\s/]+\s*)?/clear(?![A-Za-z0-9_])"],
                "require_mention": True,
                "priority": 5,
                "note": "@bot /clear [请求]：不再带上此前的群聊",
            },
        ),
    ),
    "chat": Command(
        "普通对话回复",
        (
            {"match_type": "mention", "patterns": [], "priority": 100},
            {"match_type": "reply_to_bot", "patterns": [], "priority": 100},
            {"match_type": "name_mention", "patterns": [], "priority": 110},
        ),
    ),
    "admin.review": Command(
        "私聊审核：通过、拒绝或修改",
        (
            {
                "scope": "private",
                "match_type": "keyword_prefix",
                "patterns": ["通过"],
                "arg_template": "approve {rest}",
                "allowed_roles": ["superuser"],
                "priority": 5,
            },
            {
                "scope": "private",
                "match_type": "keyword_prefix",
                "patterns": ["拒绝"],
                "arg_template": "reject {rest}",
                "allowed_roles": ["superuser"],
                "priority": 5,
            },
            {
                "scope": "private",
                "match_type": "keyword_prefix",
                "patterns": ["改"],
                "arg_template": "edit {rest}",
                "allowed_roles": ["superuser"],
                "priority": 5,
            },
        ),
        private=True,
    ),
    "admin.status": Command(
        "私聊状态查询",
        (
            {
                "scope": "private",
                "match_type": "keyword_exact",
                "patterns": ["状态", "status"],
                "allowed_roles": ["superuser"],
                "priority": 5,
            },
        ),
        private=True,
    ),
    "admin.ops": Command(
        "超级管理员用自然语言查询和修改配置（@bot ops <指令>）",
        (
            {
                "match_type": "regex",
                "patterns": ["^(?i:ops)(?![A-Za-z0-9_])"],
                "require_mention": True,
                "allowed_roles": ["superuser"],
                "priority": 5,
                "note": "超级管理员：@bot ops <指令>（私聊直接 ops <指令>），自然语言查询和修改配置",
            },
        ),
        private=True,
    ),
}
