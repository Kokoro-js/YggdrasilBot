"""A message that starts a trigger reaches its handler with the words as they were written (``bot.plugin``).

Until v0.10.33 the routed command was written out as text and parsed a second time. A request that began with ``-h``
or ``--help`` hit that parser's own options and was dropped without a reaction or a log line, and every line break of a
request became a space."""

from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.support.groups import fresh_group
from tests.support.plugin import load_plugin
from tests.support.qq import FakeQQ, incoming
from yggdrasil.admin import triggers as triggers_api
from yggdrasil.ingest.writer import IncomingMessage
from yggdrasil.moderation import review
from yggdrasil.ops import agent as ops_agent
from yggdrasil.pipeline import invoke
from yggdrasil.qq.model import Login, QQError
from yggdrasil.runtime import GroupInfo, Snapshot, TriggerRule
from yggdrasil.triggers.index import Resolved

GROUP, SELF, MEMBER, OWNER = fresh_group(), 10001, 20001, 20005
TLDR = TriggerRule(
    id=1,
    handler="tldr",
    scope="global",
    group_id=None,
    match_type="keyword_prefix",
    patterns=("tldr",),
    arg_template=None,
    require_mention=False,
    target="quoted_or_self",
    priority=10,
    cooldown_s=0,
    allowed_roles=(),
)


@pytest.fixture
def plugin(snapshot: Callable[..., Snapshot]) -> ModuleType:
    module = load_plugin()
    snapshot(groups={GROUP: GroupInfo(GROUP, "g", True, {})}, triggers=(TLDR,), superusers=frozenset({OWNER}))
    return module


def _review(args: str) -> Resolved:
    return Resolved("admin.review", 3, args, (), "self", 0, False)


@pytest.mark.usefixtures("recorded")
@pytest.mark.parametrize(
    ("said", "asked"),
    [
        ("tldr --help 是什么参数", "--help 是什么参数"),
        ("tldr -h", "-h"),
        ("tldr ?", "?"),
        ("tldr 第一行\n第二行", "第一行\n第二行"),
    ],
)
async def test_the_request_reaches_the_run_as_written(
    plugin: ModuleType, monkeypatch: pytest.MonkeyPatch, said: str, asked: str
) -> None:
    runs: list[tuple[str, str]] = []

    async def run(_qq: Any, _incoming: Any, _resolved: Resolved, handler: str, request: str) -> None:
        runs.append((handler, request))

    monkeypatch.setattr(invoke, "run", run)
    # The sender is looked up once per process to tell bots from people (``triggers.bots``); here QQ can't say.
    qq = FakeQQ({"member": QQError("no member info")}, self_id=SELF)
    m = incoming(said, group_id=GROUP, user_id=MEMBER, self_id=SELF)

    resolved = await plugin.dispatch(qq, m)
    assert resolved is not None
    await plugin.HANDLERS[resolved.handler](qq, m, resolved)

    assert runs == [("tldr", asked)]


def test_every_handler_a_rule_can_name_exists(plugin: ModuleType) -> None:
    # A rule whose handler has no code behind it would start nothing, silently.
    assert set(plugin.HANDLERS) == set(triggers_api.HANDLERS)


async def test_a_review_command_decides_the_review_it_names(
    plugin: ModuleType, monkeypatch: pytest.MonkeyPatch, recorded: list[IncomingMessage]
) -> None:
    decided: list[tuple[int, str, str, str | None]] = []

    async def decide(review_id: int, action: str, actor: str, edited_text: str | None = None) -> Any:
        decided.append((review_id, action, actor, edited_text))
        return SimpleNamespace(id=review_id, status="approved")

    monkeypatch.setattr(review, "decide", decide)
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
    m = incoming("通过 R12", group_id=None, user_id=OWNER, self_id=SELF)

    await plugin.HANDLERS["admin.review"](qq, m, _review("approve R12"))
    await plugin.HANDLERS["admin.review"](qq, m, _review("edit r13 改成这样\n第二行"))

    assert decided == [(12, "approve", f"qq:{OWNER}", None), (13, "edit", f"qq:{OWNER}", "改成这样\n第二行")]
    [first, _second] = qq.called("send")
    assert (first["group_id"], first["user_id"]) == (None, OWNER)  # answered where it was given, in private
    assert "R12 → approved" in str(first["segments"])
    assert recorded == []


async def test_a_bare_decision_in_private_goes_to_ops(plugin: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    # 「拒绝」 alone answers a request notice, not a review: the ops agent reads it.
    seen: list[str] = []

    async def run_ops(_qq: Any, _incoming: Any, instruction: str) -> str:
        seen.append(instruction)
        return "done"

    monkeypatch.setattr(ops_agent, "run_ops", run_ops)
    qq = FakeQQ(self_id=SELF)
    m = incoming("拒绝", group_id=None, user_id=OWNER, self_id=SELF)

    await plugin.HANDLERS["admin.review"](qq, m, _review("reject"))

    assert seen == ["拒绝"]
    assert qq.called("send") == []


@pytest.mark.usefixtures("recorded")
@pytest.mark.parametrize("handler", ["admin.review", "admin.status", "admin.ops"])
async def test_admin_handlers_require_superuser_even_with_open_trigger_rule(
    plugin: ModuleType,
    snapshot: Callable[..., Snapshot],
    monkeypatch: pytest.MonkeyPatch,
    handler: str,
) -> None:
    open_rule = TriggerRule(
        id=99,
        handler=handler,
        scope="global",
        group_id=None,
        match_type="keyword_prefix",
        patterns=("adm",),
        arg_template=None,
        require_mention=False,
        target="self",
        priority=10,
        cooldown_s=0,
        allowed_roles=(),  # empty means everyone in the trigger index
    )
    snapshot(groups={GROUP: GroupInfo(GROUP, "g", True, {})}, triggers=(open_rule,), superusers=frozenset({OWNER}))

    decided: list[int] = []

    async def decide(review_id: int, *_a: Any, **_k: Any) -> Any:
        decided.append(review_id)
        return SimpleNamespace(id=review_id, status="approved")

    monkeypatch.setattr(review, "decide", decide)
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil"), "member": QQError("no member info")}, self_id=SELF)

    non_su = incoming("adm approve R1", group_id=None, user_id=MEMBER, self_id=SELF)
    assert await plugin.dispatch(qq, non_su) is None
    # Defense in depth: even calling the handler directly does nothing for non-superusers.
    await plugin.HANDLERS[handler](qq, non_su, Resolved(handler, 99, "approve R1", (), "self", 0, False))
    assert decided == []
    assert qq.called("send") == []

    su = incoming("adm approve R1", group_id=None, user_id=OWNER, self_id=SELF)
    matched = await plugin.dispatch(qq, su)
    assert matched is not None
    assert matched.handler == handler
