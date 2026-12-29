"""What the commands do (``triggers.commands``): one function each, given the message and what its rule made of it."""

from collections.abc import Callable, Coroutine
from typing import Any

from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.delivery.send import send_reply_text
from yggdrasil.domain.memory.privacy import forget_user, set_opt_out
from yggdrasil.domain.moderation import review
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.normalize import normalize
from yggdrasil.runs.agent import background
from yggdrasil.runs.linkcard import run as linkcard
from yggdrasil.runs.ops import agent as ops
from yggdrasil.runs.pipeline import invoke


async def _tldr(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    await invoke.run(qq, incoming, resolved, "tldr", resolved.args)


async def _chat(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    await invoke.run(qq, incoming, resolved, "chat", resolved.args)


async def _clear(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    """The group's chat up to here stays out of its requests; what follows the command is one."""
    if incoming.group_id is None:
        return
    await background.cut(incoming.group_id, incoming.time)
    if resolved.args or normalize(incoming.segments).attachments:
        await _chat(qq, incoming, resolved)
    else:
        await _say(qq, incoming, "好，之后回答不再带上这条之前的群聊。以前的内容还在，要用就让我去搜。")


async def _say(qq: QQ, incoming: Incoming, text: str) -> None:
    """Answer a command with a line of text, where it was given."""
    await send_reply_text(
        qq,
        group_id=incoming.group_id,
        user_id=incoming.user_id,
        trigger_message_id=incoming.message_id,
        quote=snapshot().settings(incoming.group_id).interaction.quote_reply,
        text=text,
    )


async def _optout(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    if incoming.group_id is None:
        return
    await set_opt_out(incoming.group_id, incoming.user_id, True)
    await _say(qq, incoming, "好，之后不再整理你的画像（聊天记录仍按群规则保存）。想恢复就说「记得我」。")


async def _optin(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    if incoming.group_id is None:
        return
    await set_opt_out(incoming.group_id, incoming.user_id, False)
    await _say(qq, incoming, "好，重新开始记住你。")


async def _forget(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    if incoming.group_id is None:
        return
    await forget_user(incoming.group_id, incoming.user_id)
    await set_opt_out(incoming.group_id, incoming.user_id, True)
    await _say(qq, incoming, "已删除你的画像，并且之后不再整理。")


async def _review(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    """``approve|reject|edit R<id> [new text]``, in a private chat (the trigger rules write the first word)."""
    if incoming.group_id is not None or incoming.user_id not in snapshot().superusers:
        return
    action, _, rest = resolved.args.partition(" ")
    raw_id, _, text = rest.strip().partition(" ")
    try:
        review_id = review.parse_review_id(raw_id)
    except review.ReviewError:
        review_id = None
    if action not in ("approve", "reject", "edit") or review_id is None:
        # No R<id>: not a plain review command (e.g. 「同意」/「拒绝」 to a request note); let ops read it.
        await ops.run_ops(qq, incoming, incoming.text)
        return
    try:
        item = await review.decide(review_id, action, f"qq:{incoming.user_id}", text.strip() or None)
    except review.ReviewError as e:
        await _say(qq, incoming, str(e))
        return
    await _say(qq, incoming, f"R{item.id} → {item.status}")


async def _status(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    snap = snapshot()
    if incoming.user_id not in snap.superusers:
        return
    enabled = [g for g in snap.groups.values() if g.enabled]
    await _say(
        qq,
        incoming,
        f"config v{snap.version}\n群：{', '.join(f'{g.name}({g.group_id})' for g in enabled) or '无'}\n"
        f"路由：{', '.join(sorted(snap.routes)) or '无'}\n待审核：{review.pending_count}",
    )


async def _ops(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    # The trigger's allowed_roles is editable; this is not.
    if incoming.user_id in snapshot().superusers:
        await ops.run_ops(qq, incoming, resolved.args)


# Every name in ``triggers.commands.COMMANDS``.
HANDLERS: dict[str, Callable[[QQ, Incoming, Resolved], Coroutine[Any, Any, None]]] = {
    "tldr": _tldr,
    "chat": _chat,
    "linkcard": linkcard.run,
    "context.clear": _clear,
    "privacy.optout": _optout,
    "privacy.optin": _optin,
    "privacy.forget": _forget,
    "admin.review": _review,
    "admin.status": _status,
    "admin.ops": _ops,
}
