"""Bans: for a set time the bot does not answer a member, and marks what he asks for with the ban reaction instead."""

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import ModuleType

import pytest

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.plugin import load_plugin
from tests.support.qq import FakeQQ, incoming
from tests.support.triggers import TLDR
from yggdrasil.core.runtime import GroupInfo, Snapshot
from yggdrasil.domain.chat.writer import IncomingMessage
from yggdrasil.qq.model import Incoming, QQError
from yggdrasil.runs.agent.deps import OpsState
from yggdrasil.runs.ops.tools import ban_user, unban_user

GROUP, OTHER_GROUP, SELF = fresh_group(), fresh_group(), 10001
MEMBER, OWNER, OPERATOR = 21001, 21002, 39002
SOON, PAST = datetime.now(UTC) + timedelta(hours=1), datetime.now(UTC) - timedelta(seconds=1)
IN_PRIVATE = dataclasses.replace(TLDR, id=2, scope="private")  # a private chat starts only rules of its own


@pytest.fixture
def plugin(snapshot: Callable[..., Snapshot]) -> ModuleType:
    module = load_plugin()
    groups = {g: GroupInfo(g, "g", True, {}) for g in (GROUP, OTHER_GROUP)}
    snapshot(groups=groups, triggers=(TLDR, IN_PRIVATE), superusers=frozenset({OWNER}))
    return module


def _connection() -> FakeQQ:
    """Our own connection: reactions go through, and QQ does not say who is a bot."""
    return FakeQQ({"react": None, "member": QQError("no member info")}, self_id=SELF)


def asks(user_id: int, group_id: int | None = GROUP, message_id: int = 7) -> Incoming:
    return incoming(
        "tldr https://example.com/post", group_id=group_id, user_id=user_id, self_id=SELF, message_id=message_id
    )


async def started(plugin: ModuleType, qq: FakeQQ, m: Incoming) -> bool:
    """Whether the message starts a command."""
    return await plugin.dispatch(qq, m) is not None


async def test_a_banned_member_gets_the_ban_reaction_and_nothing_else(
    plugin: ModuleType, snapshot: Callable[..., Snapshot], recorded: list[IncomingMessage]
) -> None:
    snapshot(bans={(MEMBER, None): SOON})
    qq = _connection()

    assert not await started(plugin, qq, asks(MEMBER))

    assert qq.called("react") == [{"group_id": GROUP, "message_id": 7, "emoji": "38"}]
    assert [m.user_id for m in recorded] == [MEMBER]  # what he says is still part of the chat


async def test_a_ban_holds_only_where_and_while_it_was_set(
    plugin: ModuleType, snapshot: Callable[..., Snapshot]
) -> None:
    snapshot(bans={(MEMBER, GROUP): SOON, (MEMBER + 1, None): PAST, (OWNER, None): SOON})
    qq = _connection()

    assert not await started(plugin, qq, asks(MEMBER))  # banned in this group
    assert await started(plugin, qq, asks(MEMBER, OTHER_GROUP))  # and in no other
    assert await started(plugin, qq, asks(MEMBER + 1))  # a ban that ran out
    assert await started(plugin, qq, asks(OWNER))  # a superuser is never shut out
    assert len(qq.called("react")) == 1


async def test_in_a_private_chat_a_banned_member_is_ignored_without_a_reaction(
    plugin: ModuleType, snapshot: Callable[..., Snapshot]
) -> None:
    snapshot(bans={(MEMBER, None): SOON, (MEMBER + 1, GROUP): SOON})
    qq = _connection()

    assert not await started(plugin, qq, asks(MEMBER, None))
    assert await started(plugin, qq, asks(MEMBER + 1, None))  # banned in one group: private chats are not that group
    assert qq.called("react") == []  # QQ has no reactions in private chats


@pytest.mark.db
async def test_the_superuser_bans_and_unbans_in_one_call_each(snapshot: Callable[..., Snapshot]) -> None:
    snapshot(groups={GROUP: GroupInfo(GROUP, "g", True, {})}, superusers=frozenset({OWNER, OPERATOR}))
    ctx = run_ctx(group_id=None, user_id=OPERATOR, task="ops", ops=OpsState())

    assert (await ban_user(ctx, MEMBER, 1440, reason="刷屏")).startswith(f"已封禁 {MEMBER}（所有群和私聊）")
    assert (await ban_user(ctx, MEMBER, 30, group_id=GROUP)).startswith(f"已封禁 {MEMBER}（群 {GROUP}）")
    assert (await ban_user(ctx, OWNER, 60)).startswith("[失败]")

    assert await unban_user(ctx, MEMBER) == f"已解除 {MEMBER} 的封禁（2 条）"
    assert (await unban_user(ctx, MEMBER)).startswith("[失败]")  # nothing left to lift
