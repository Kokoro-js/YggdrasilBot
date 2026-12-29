"""NoneBot plugin: ingest every whitelisted group message, route triggers, run handlers.

Every QQ event goes through ``route`` (an ``event_preprocessor``) once: the protocol's client (``qq.client``) turns
it into a recall, a request/notice to record (``events``) or an ``Incoming`` message. A message is routed against the
DB-driven trigger index (``dispatch``), and the handler of the trigger it starts is called with what the index
resolved. Nothing parses the request a second time: its words reach the handler as they were written.
"""

import asyncio
from datetime import UTC, datetime

from nonebot import get_driver
from nonebot.adapters import Bot, Event
from nonebot.message import event_preprocessor

from yggdrasil.app.bot.commands import HANDLERS
from yggdrasil.core.inflight import spawn as _spawn
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATIONS, TRIGGERS_MATCHED
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain import events
from yggdrasil.domain.chat.backfill import keep_quoted, request_backfill
from yggdrasil.domain.chat.writer import WRITER, IncomingMessage
from yggdrasil.domain.delivery import private
from yggdrasil.domain.delivery.send import react
from yggdrasil.domain.triggers.bots import sent_by_bot
from yggdrasil.domain.triggers.index import MatchInput, Resolved, TriggerIndex, with_mentions
from yggdrasil.qq import state as bot_state
from yggdrasil.qq.client import QQ, client
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.normalize import normalize
from yggdrasil.runs.execution import ratelimit, recalls


def _qq(bot: Bot) -> QQ | None:
    try:
        return client(bot)
    except TypeError:
        return None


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
        # Requests and notices: recorded in bot_events, policy in yggdrasil.domain.events (never posts to groups).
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
    resolved = TriggerIndex(snap).match(
        MatchInput(
            scope=scope,
            group_id=group_id,
            text=incoming.text,
            to_me=incoming.to_me,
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
