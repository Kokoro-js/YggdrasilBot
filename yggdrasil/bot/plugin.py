"""NoneBot plugin: ingest every whitelisted group message, route triggers, run handlers.

Every QQ event goes through ``route`` (an ``event_preprocessor``) once: the protocol's client (``qq.client``) turns
it into a recall, a request/notice to record (``events``) or an ``Incoming`` message. A message is routed against the
DB-driven trigger index (``dispatch``), and the handler of the trigger it starts is called with what the index
resolved. Nothing parses the request a second time: its words reach the handler as they were written.
"""

import asyncio
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from typing import Any

from nonebot import get_driver
from nonebot.adapters import Bot, Event
from nonebot.message import event_preprocessor
from nonebot.plugin import PluginMetadata

from yggdrasil.backfill import keep_quoted, request_backfill
from yggdrasil.core.inflight import spawn as _spawn
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATIONS, TRIGGERS_MATCHED
from yggdrasil.delivery import private
from yggdrasil.delivery.send import react
from yggdrasil.execution import recalls
from yggdrasil.ingest.normalize import normalize
from yggdrasil.ingest.writer import WRITER, IncomingMessage
from yggdrasil.pipeline import ratelimit
from yggdrasil.qq import state as bot_state
from yggdrasil.qq.client import QQ, client
from yggdrasil.qq.model import Incoming
from yggdrasil.runtime import snapshot
from yggdrasil.triggers.bots import sent_by_bot
from yggdrasil.triggers.index import MatchInput, Resolved, current, with_mentions

__plugin_meta__ = PluginMetadata(
    name="yggdrasil",
    description="Group-chat TL;DR, replies and background memory",
    usage="see dashboard",
    type="application",
    supported_adapters={"~milky", "~onebot.v11"},
)


def _qq(bot: Bot) -> QQ | None:
    try:
        return client(bot)
    except TypeError:
        return None


def _mentions_me(incoming: Incoming) -> bool:
    """@bot anywhere in the message: ``to_me`` covers an @ at the start or end, one in the middle stays a
    ``mention`` segment."""
    return incoming.to_me or any(
        seg["type"] == "mention" and seg["data"].get("user_id") == incoming.self_id for seg in incoming.segments
    )


# --- routing -----------------------------------------------------------------


@event_preprocessor
async def route(bot: Bot, event: Event) -> None:
    qq = _qq(bot)
    if qq is None:
        return
    # Milky has no heartbeat events: a live connection that delivers events is alive.
    if qq.protocol == "milky" or event.get_event_name() == "meta_event.heartbeat":
        bot_state.heartbeat(bot.self_id)
    if (recalled := qq.recalled(event)) is not None:
        _recall(*recalled)
        return
    if (observed := qq.observe(event)) is not None:
        from yggdrasil import events

        # Requests and notices: recorded in bot_events, policy in yggdrasil.events (never posts to groups).
        _spawn(events.handle(qq, observed))
        return
    incoming = await qq.incoming(event)
    if incoming is not None and (resolved := await dispatch(qq, incoming)) is not None:
        start(qq, incoming, resolved)


async def dispatch(qq: QQ, incoming: Incoming) -> Resolved | None:
    """Store a group message, and say which trigger it (or a private message) starts, if any."""
    snap = snapshot()
    group_id = incoming.group_id
    if incoming.user_id == incoming.self_id:
        # The bot records what it sends itself (``delivery.send.record_self``, with the forward's nodes and the
        # pictures' blobs); Yogurt also reports those messages back (``reportSelfMessage``), which stored them twice.
        return None
    if group_id is not None:
        if not snap.group_enabled(group_id):
            return None
        if incoming.reply_from_quote and incoming.reply is not None:
            # Before the message itself, so the two are stored in the order they were said. A failure costs only
            # the quoted message: this one is stored either way.
            try:
                await keep_quoted(group_id, incoming.reply, incoming.self_id)
            except Exception as e:
                LOGGER.warning("keeping quoted message {} failed: {!r}", incoming.reply.message_id, e)
        WRITER.submit(
            IncomingMessage(
                group_id=group_id,
                user_id=incoming.user_id,
                qq_message_id=incoming.message_id,
                message_seq=incoming.seq,
                sent_at=datetime.fromtimestamp(incoming.time, UTC),
                sender_name=incoming.sender.name.strip(),
                segments=incoming.segments,
            )
        )
        bot_state.last_group_message[group_id] = incoming.message_id
        scope, role = "group", incoming.sender.role
    else:
        said = normalize(incoming.segments).text
        await private.keep(incoming.user_id, said, is_self=False, message_id=incoming.message_id)
        scope, role = "private", "member"
    if incoming.user_id in snap.superusers:
        role = "superuser"
    reply = incoming.reply
    resolved = current().match(
        MatchInput(
            scope=scope,
            group_id=group_id,
            text=incoming.text,
            to_me=_mentions_me(incoming),
            replied_to_bot=reply is not None and reply.sender.user_id == incoming.self_id,
            role=role,
            mentions=with_mentions(incoming.segments, incoming.self_id),
        )
    )
    if resolved is None:
        return None
    # Trigger rules are editable (empty allowed_roles means everyone); admin.* is always superuser-only.
    if resolved.handler.startswith("admin.") and role != "superuser":
        LOGGER.warning("ignored {} trigger from non-superuser {}", resolved.handler, incoming.user_id)
        return None
    if group_id is not None and role != "superuser" and await sent_by_bot(qq, incoming, snap.settings(group_id)):
        LOGGER.info("ignored {} trigger from bot {} in group {}", resolved.handler, incoming.user_id, group_id)
        return None
    if not await ratelimit.cooldown(resolved.rule_id, incoming.user_id, resolved.cooldown_s):
        return None
    if role != "superuser" and snap.banned(incoming.user_id, group_id):
        LOGGER.info("ignored {} trigger from banned user {} in group {}", resolved.handler, incoming.user_id, group_id)
        INVOCATIONS.add(1, {"handler": resolved.handler, "outcome": "banned"})
        await react(qq, group_id, incoming.message_id, snap.settings(group_id).interaction.banned_emoji)
        return None
    TRIGGERS_MATCHED.add(1, {"handler": resolved.handler, "scope": scope})
    return resolved


def start(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    """Run the handler of the trigger ``incoming`` starts, in the background."""
    handler = HANDLERS.get(resolved.handler)
    if handler is None:
        LOGGER.error("trigger rule {} names handler {!r}, which does not exist", resolved.rule_id, resolved.handler)
        return
    _spawn(handler(qq, incoming, resolved))


def _recall(group_id: int, message_id: int) -> None:
    recalls.recall(group_id, message_id)  # a run it triggered stops before answering
    if snapshot().group_enabled(group_id):
        _spawn(WRITER.mark_recalled(group_id, message_id))


# --- handlers ----------------------------------------------------------------


async def _tldr(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.pipeline.invoke import run

    await run(qq, incoming, resolved, "tldr", resolved.args)


async def _chat(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.pipeline.invoke import run

    await run(qq, incoming, resolved, "chat", resolved.args)


async def _xcard(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.xcard.run import run

    await run(qq, incoming, resolved)


async def _clear(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    """The group's chat up to here stays out of its requests; what follows the command is one."""
    from yggdrasil.agent import background

    if incoming.group_id is None:
        return
    await background.cut(incoming.group_id, incoming.time)
    if resolved.args or normalize(incoming.segments).attachments:
        await _chat(qq, incoming, resolved)
    else:
        await _say(qq, incoming, "好，之后回答不再带上这条之前的群聊。以前的内容还在，要用就让我去搜。")


async def _say(qq: QQ, incoming: Incoming, text: str) -> None:
    """Answer a command with a line of text, where it was given."""
    from yggdrasil.delivery.send import send_text

    ident = await bot_state.identity(qq)
    group_id = incoming.group_id
    quote = group_id is not None and bot_state.should_quote(
        group_id, incoming.message_id, snapshot().settings(group_id).interaction.quote_reply
    )
    await send_text(
        qq,
        group_id=group_id,
        user_id=incoming.user_id,
        reply_to=incoming.message_id if quote else None,
        text=text,
        self_id=ident.self_id,
        nickname=ident.nickname,
    )


async def _optout(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.memory.privacy import set_opt_out

    if incoming.group_id is None:
        return
    await set_opt_out(incoming.group_id, incoming.user_id, True)
    await _say(qq, incoming, "好，之后不再整理你的画像（聊天记录仍按群规则保存）。想恢复就说「记得我」。")


async def _optin(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.memory.privacy import set_opt_out

    if incoming.group_id is None:
        return
    await set_opt_out(incoming.group_id, incoming.user_id, False)
    await _say(qq, incoming, "好，重新开始记住你。")


async def _forget(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.memory.privacy import forget_user, set_opt_out

    if incoming.group_id is None:
        return
    await forget_user(incoming.group_id, incoming.user_id)
    await set_opt_out(incoming.group_id, incoming.user_id, True)
    await _say(qq, incoming, "已删除你的画像，并且之后不再整理。")


async def _review(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    """``approve|reject|edit R<id> [new text]``, in a private chat (the trigger rules write the first word)."""
    from yggdrasil.moderation.review import ReviewError, decide, parse_review_id

    if incoming.group_id is not None or incoming.user_id not in snapshot().superusers:
        return
    action, _, rest = resolved.args.partition(" ")
    raw_id, _, text = rest.strip().partition(" ")
    try:
        review_id = parse_review_id(raw_id)
    except ReviewError:
        review_id = None
    if action not in ("approve", "reject", "edit") or review_id is None:
        # No R<id>: not a plain review command (e.g. 「同意」/「拒绝」 to a request note); let ops read it.
        from yggdrasil.ops.agent import run_ops

        await run_ops(qq, incoming, incoming.text)
        return
    try:
        item = await decide(review_id, action, f"qq:{incoming.user_id}", text.strip() or None)
    except ReviewError as e:
        await _say(qq, incoming, str(e))
        return
    await _say(qq, incoming, f"R{item.id} → {item.status}")


async def _status(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.moderation.review import pending_count

    snap = snapshot()
    if incoming.user_id not in snap.superusers:
        return
    enabled = [g for g in snap.groups.values() if g.enabled]
    await _say(
        qq,
        incoming,
        f"config v{snap.version}\n群：{', '.join(f'{g.name}({g.group_id})' for g in enabled) or '无'}\n"
        f"路由：{', '.join(sorted(snap.routes)) or '无'}\n待审核：{pending_count}",
    )


async def _ops(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    from yggdrasil.ops.agent import run_ops

    # The trigger's allowed_roles is editable; this is not.
    if incoming.user_id in snapshot().superusers:
        await run_ops(qq, incoming, resolved.args)


# What a trigger rule's ``handler`` names (described for the console in ``stores.triggers.HANDLERS``).
HANDLERS: dict[str, Callable[[QQ, Incoming, Resolved], Coroutine[Any, Any, None]]] = {
    "tldr": _tldr,
    "chat": _chat,
    "xcard": _xcard,
    "context.clear": _clear,
    "privacy.optout": _optout,
    "privacy.optin": _optin,
    "privacy.forget": _forget,
    "admin.review": _review,
    "admin.status": _status,
    "admin.ops": _ops,
}

# --- lifecycle ---------------------------------------------------------------

driver = get_driver()


@driver.on_bot_connect
async def _connected(bot: Bot) -> None:
    qq = _qq(bot)
    if qq is None:
        return
    bot_state.mark_connected(bot.self_id)
    ident = await bot_state.identity(qq)
    LOGGER.info("bot connected via {}: {} ({})", qq.protocol, ident.nickname, ident.self_id)
    _spawn(_catch_up(datetime.now(UTC)))


async def _catch_up(connected_at: datetime) -> None:
    """Store what was said while no pod held the connection (rolling update, protocol restart).

    Triggers sent in that gap are not answered; only the history is filled in.
    """
    await asyncio.sleep(10)  # let the old pod's last ingest flush land, so nothing is stored twice
    for gid, group in snapshot().groups.items():
        if group.enabled:
            request_backfill(gid, before=connected_at)


@driver.on_bot_disconnect
async def _disconnected(bot: Bot) -> None:
    if _qq(bot) is None:
        return
    bot_state.mark_disconnected(bot.self_id)
    LOGGER.warning("bot disconnected: {}", bot.self_id)
