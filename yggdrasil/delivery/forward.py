"""Replies as merged forwards: Markdown stripping and splitting, the nodes (sections with the pictures they embed,
attached pictures, sources, metadata), the send, and recovering a forward QQ didn't confirm from the group's history;
one QQ rejects is tried again, then without its pictures, and only then goes out once as plain text."""

import asyncio
import base64
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from yggdrasil.core.log import LOGGER
from yggdrasil.delivery import private
from yggdrasil.delivery.send import (
    SEND_IMAGE_TIMEOUT_S,
    MessageDropped,
    keep_pictures,
    notify_dropped,
    own_image,
    record_self,
    send_text,
)
from yggdrasil.qq import segments as seg
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Dropped, Node, QQError, Sent, Unconfirmed
from yggdrasil.qq.segments import ForwardNodeData, Segment
from yggdrasil.schema import BotReply
from yggdrasil.settings import InteractionSettings

# Code is kept verbatim (only its fences and backticks go): emphasis rules would eat ``__init__`` or ``*args``.
_MD_CODE_BLOCK = re.compile(r"```[a-zA-Z0-9_+-]*\n?(.*?)(?:```|\Z)", re.DOTALL)
_MD_CODE = re.compile(r"`([^`\n]+)`")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
# ``__x__`` is left alone: models bold with ``**``, and in prose ``__`` is a Python dunder far more often.
_MD_BOLD = re.compile(r"\*\*(?!\s)(.+?)(?<!\s)\*\*")
_MD_ITALIC = re.compile(r"(?<![*\w])\*(?![\s*])(.+?)(?<![\s*])\*(?!\*)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_MD_BULLET = re.compile(r"^(\s*)[*+]\s+", re.MULTILINE)
_CODE_SLOT = re.compile("\x00(\\d+)\x00")
# First line of the metadata node; expand_forward also uses it to skip that node in forwards stored before it was
# left out of our records.
# Matches leading markdown headings / bullets left in metadata parsing.


def strip_markdown(text: str) -> str:
    code: list[str] = []

    def stash(m: re.Match[str]) -> str:
        code.append(m.group(1))
        return f"\x00{len(code) - 1}\x00"

    text = _MD_CODE_BLOCK.sub(stash, text.replace("\x00", ""))
    text = _MD_CODE.sub(stash, text)
    text = _MD_HEADING.sub("", text)
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_ITALIC.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1 (\2)", text)
    text = _MD_BULLET.sub(r"\1- ", text)
    return _CODE_SLOT.sub(lambda m: code[int(m.group(1))], text).strip()


def split_text(text: str, limit: int) -> list[str]:
    """Split on paragraph, then line boundaries, hard-cutting only if a single line is too long."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for para in re.split(r"(\n\s*\n)", text):
        if len(current) + len(para) <= limit:
            current += para
            continue
        if current.strip():
            chunks.append(current.strip())
        current = ""
        while len(para) > limit:
            cut = para.rfind("\n", 0, limit)
            cut = cut if cut > limit // 2 else limit
            chunks.append(para[:cut].strip())
            para = para[cut:]
        current = para
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


type Picture = tuple[bytes, str]  # an image to send and its caption ("" for none)


def build_nodes(
    reply: BotReply,
    meta_text: str | None,
    cfg: InteractionSettings,
    *,
    self_id: int,
    nickname: str,
    images: Mapping[str, Picture] | None = None,
    attached: Sequence[Picture] = (),
) -> list[Node]:
    """Each section's text, then the pictures its ``Section.images`` name (``images``: what the handles resolved to;
    one missing there is left out), then the ``attached`` pictures, the sources and the metadata.

    Within ``forward_max_nodes`` the pictures keep room for at least one text node (later ones are left out); text
    past the rest is merged into one node, and the pictures it passes follow that node.
    """
    images = images or {}
    sections = list(reply.sections)
    if len(sections) > cfg.max_sections:
        # Hard cap behind the prompt's "at most two sections": fold the rest into the last kept one.
        keep, extra = sections[: cfg.max_sections - 1], sections[cfg.max_sections - 1 :]
        merged = "\n\n".join(s.content for s in extra)
        embedded = [k for s in extra for k in s.images]
        sections = [*keep, extra[0].model_copy(update={"content": merged, "images": embedded})]
    items: list[str | Picture] = []
    for section in sections:
        items += split_text(strip_markdown(section.content), cfg.node_max_chars)
        items += [images[k] for k in section.images if k in images]
    items += attached

    limit = max(1, cfg.forward_max_nodes - (1 if meta_text else 0) - (1 if reply.sources else 0))
    texts = sum(isinstance(i, str) for i in items)
    room = limit - (1 if texts else 0)
    kept: list[str | Picture] = []
    pictures = 0
    for item in items:
        if not isinstance(item, str):
            if pictures == room:
                continue
            pictures += 1
        kept.append(item)
    if len(kept) < len(items):
        LOGGER.warning("forward has room for {} pictures; {} left out", room, len(items) - len(kept))
    text_room = limit - pictures

    nodes: list[Node] = []
    tail: list[str] = []  # text past text_room, merged into one node
    after: list[Picture] = []  # the pictures among that text, placed after it
    seen = 0
    for item in kept:
        if isinstance(item, str):
            seen += 1
            if texts > text_room and seen >= text_room:
                tail.append(item)
            else:
                nodes.append(Node(self_id, nickname, [seg.text(item)]))
        elif tail:
            after.append(item)
        else:
            nodes.append(_picture_node(item, self_id, nickname))
    if tail:
        nodes.append(Node(self_id, nickname, [seg.text("\n\n".join(tail))]))
        nodes += [_picture_node(p, self_id, nickname) for p in after]
    if reply.sources:
        nodes.append(Node(self_id, nickname, [seg.text(_sources_text(reply))]))
    if meta_text:
        nodes.append(Node(self_id, nickname, [seg.text(meta_text)]))
    return nodes


def _picture_node(picture: Picture, self_id: int, nickname: str) -> Node:
    image, caption = picture
    segs = [seg.image("base64://" + base64.b64encode(image).decode())]
    if caption:
        segs.insert(0, seg.text(caption + "\n"))
    return Node(self_id, nickname, segs)


def _sources_text(reply: BotReply) -> str:
    return "来源\n" + "\n".join(f"- {s.label}" + (f"\n  {s.url}" if s.url else "") for s in reply.sources[:10])


_CUT = "\n……（后文过长，已省略）"


def reply_text(reply: BotReply, cfg: InteractionSettings) -> str:
    """The answer as one plain message, for when the forward can't be sent: cut to ``node_max_chars``."""
    parts = [reply.title or "", *(strip_markdown(s.content) for s in reply.sections)]
    if reply.sources:
        parts.append(_sources_text(reply))
    chunks = split_text("\n\n".join(p for p in parts if p.strip()), cfg.node_max_chars - len(_CUT))
    return chunks[0] + _CUT if len(chunks) > 1 else chunks[0]


# Forwards carry pictures too (rendered pages, the reply's embedded images), which QQ uploads before it confirms.
SEND_FORWARD_TIMEOUT_S = SEND_IMAGE_TIMEOUT_S
# An unconfirmed forward is looked for in the group's latest history: checks after these pauses (QQ may still be
# posting it), on a page this long, allowing for this much clock difference between us and QQ.
FORWARD_CHECK_DELAYS_S = (0.0, 5.0, 10.0)
_HISTORY_PAGE = 30
_CLOCK_SKEW_S = 5
# A forward QQ rejects is sent again after this pause, and once more without its pictures. 2026-12-05: a rendered
# picture's upload failed ("highway upload error_code=101"), the whole answer went out as one 742-character text
# without it, and the same picture went through a minute later.
RETRY_PAUSE_S = 3.0
NO_PICTURES = "（这里的图片没能发出来。）"


def _forward_id(segments: list[Segment]) -> str:
    """Id of the forward in a message, or ""."""
    for s in segments:
        if s.get("type") == "forward" and (forward_id := (s.get("data") or {}).get("forward_id")):
            return str(forward_id)
    return ""


def _text_key(segments: list[Segment]) -> str:
    text = "".join(str((s.get("data") or {}).get("text", "")) for s in segments if s.get("type") == "text")
    return "".join(text.split())[:60]


async def _is_ours(qq: QQ, forward_id: str, first: str) -> bool | None:
    """Whether the forward ``forward_id`` opens with our first node (another run may have posted one meanwhile).
    None: can't tell."""
    try:
        nodes = await qq.forward(forward_id)
    except Exception as e:
        LOGGER.warning("fetching forward {} after an unconfirmed send: {}", forward_id, e)
        return None
    theirs = _text_key(nodes[0].segments) if nodes else ""
    if not theirs or not first:
        return None
    return theirs == first


async def _find_own_forward(
    qq: QQ, group_id: int, self_id: int, since: float, nodes: list[Node]
) -> tuple[int, str] | Literal["absent", "unknown"]:
    """(QQ id, forward id) of our forward in the group posted at ``since`` or later. "absent" only when the history
    reaches back to the send and no bot forward on it could be ours; else "unknown"."""
    first = _text_key(nodes[0].segments) if nodes else ""
    checked: dict[str, bool | None] = {}
    covered = False
    for delay in FORWARD_CHECK_DELAYS_S:
        await asyncio.sleep(delay)
        try:
            page = await qq.history(group_id, limit=_HISTORY_PAGE)
        except Exception as e:
            LOGGER.warning("history of {} after an unconfirmed forward: {}", group_id, e)
            covered = False
            continue
        for m in page:
            if m.sender.user_id != self_id or m.time < since - _CLOCK_SKEW_S:
                continue
            forward_id = _forward_id(m.segments)
            if not forward_id or forward_id in checked:
                continue
            checked[forward_id] = mine = await _is_ours(qq, forward_id, first)
            if mine:
                return m.message_id, forward_id
        covered = bool(page) and min(m.time for m in page) <= since - _CLOCK_SKEW_S
    return "absent" if covered and None not in checked.values() else "unknown"


async def _sent_forward_id(qq: QQ, group_id: int, user_id: int, message_id: int) -> str:
    """The id of a forward we just sent, read back from the message (Milky's send returns none); "" when QQ won't
    say. Only our record needs it: the record keeps the nodes, so the forward reads without it."""
    try:
        sent = await qq.message(group_id=group_id, user_id=user_id, message_id=message_id)
    except Exception as e:
        LOGGER.warning("fetching sent forward {} for its id failed: {}", message_id, e)
        return ""
    return _forward_id(sent.segments)


async def _record_forward(
    group_id: int,
    self_id: int,
    nickname: str,
    message_id: int,
    forward_id: str,
    title: str,
    nodes: list[Node],
    meta_text: str | None,
) -> None:
    # Keep the node texts and pictures with our own record, so a later "reply to the bot's forward" reads what was in
    # it without asking QQ (which may not hand self-sent forwards back).
    data = {
        "forward_id": forward_id,
        "title": title,
        "preview": [],
        "summary": "",
        "nodes": await _stored_nodes(nodes, meta_text),
    }
    record_self(group_id, self_id, nickname, message_id, [{"type": "forward", "data": data}])


def _has_picture(node: Node) -> bool:
    return any(s["type"] == "image" for s in node.segments)


def _without_pictures(nodes: list[Node]) -> list[Node]:
    """``nodes`` less the picture nodes (captions included), a note standing where the first one was."""
    first = next(i for i, n in enumerate(nodes) if _has_picture(n))
    note = Node(nodes[first].user_id, nodes[first].name, [seg.text(NO_PICTURES)])
    return [note if i == first else n for i, n in enumerate(nodes) if i == first or not _has_picture(n)]


async def _post(qq: QQ, group_id: int | None, user_id: int, nodes: list[Node]) -> tuple[list[Node], Sent | QQError]:
    """Send ``nodes`` as a forward; one QQ rejects is tried again as it is, then without its pictures. Returns the
    nodes of the last try and what came of it. ``Dropped`` and ``Unconfirmed`` are not rejections: nothing follows
    them, a second send could post the answer twice."""
    *retries, last = [nodes, nodes, *([_without_pictures(nodes)] if any(map(_has_picture, nodes)) else [])]
    for attempt in retries:
        try:
            return attempt, await qq.send_forward(
                group_id=group_id, user_id=user_id, nodes=attempt, reply_timeout=SEND_FORWARD_TIMEOUT_S
            )
        except QQError as e:
            if isinstance(e, Dropped | Unconfirmed):
                return attempt, e
            LOGGER.warning("forward to {} failed ({}); trying again", group_id or user_id, e)
            await asyncio.sleep(RETRY_PAUSE_S)
    try:
        return last, await qq.send_forward(
            group_id=group_id, user_id=user_id, nodes=last, reply_timeout=SEND_FORWARD_TIMEOUT_S
        )
    except QQError as e:
        return last, e


async def send_forward(
    qq: QQ,
    *,
    group_id: int | None,
    user_id: int,
    reply: BotReply,
    meta_text: str | None,
    cfg: InteractionSettings,
    self_id: int,
    nickname: str,
    images: Mapping[str, Picture] | None = None,
    attached: Sequence[Picture] = (),
) -> int | None:
    """The reply as a merged forward; returns the QQ id of what was sent.

    A forward QQ rejects outright is tried again (:func:`_post`). A group forward QQ didn't confirm (``Unconfirmed``:
    no answer within ``SEND_FORWARD_TIMEOUT_S``, or a "maybe delivered" failure) is looked for in the group's
    history; found, and opening with our first node, it counts as sent. Missing from history that reaches back to
    the send (and carrying no pictures that may still be uploading), or rejected every time, it failed and the answer
    goes out once as plain text instead. None: most likely sent (an unconfirmed private forward, or history that
    can't tell), so it must not be sent again; like ``send_image``.
    ``images`` and ``attached`` are the pictures, placed as :func:`build_nodes` says.
    """
    title = (reply.title or "回复")[:30]  # only for our own message record; never sent as a preview
    target = group_id or user_id
    started = time.time()
    nodes, outcome = await _post(
        qq,
        group_id,
        user_id,
        build_nodes(reply, meta_text, cfg, self_id=self_id, nickname=nickname, images=images, attached=attached),
    )
    if isinstance(outcome, Sent):
        if group_id is None:
            await private.keep(user_id, reply_text(reply, cfg), is_self=True, message_id=outcome.message_id)
            return outcome.message_id
        forward_id = outcome.forward_id or await _sent_forward_id(qq, group_id, user_id, outcome.message_id)
        await _record_forward(group_id, self_id, nickname, outcome.message_id, forward_id, title, nodes, meta_text)
        return outcome.message_id
    if group_id is not None and isinstance(outcome, Dropped):
        # Not "maybe delivered": QQ answered and posted nothing. The text copy would carry the same content.
        LOGGER.warning("forward to {} was dropped by QQ: {}", target, outcome)
        await notify_dropped(qq, group_id, self_id, nickname)
        raise MessageDropped(str(outcome)) from outcome
    if not isinstance(outcome, Unconfirmed):
        LOGGER.warning("forward to {} failed, sending the answer as text: {}", target, outcome)
    elif group_id is None:
        LOGGER.warning("forward to {} was not confirmed ({}); counting it as sent", target, outcome)
        await private.keep(user_id, reply_text(reply, cfg), is_self=True)
        return None
    else:
        match await _find_own_forward(qq, group_id, self_id, started, nodes):
            case (message_id, forward_id):
                LOGGER.info(
                    "forward to {} was not confirmed ({}) but is in the history as {}", target, outcome, message_id
                )
                await _record_forward(group_id, self_id, nickname, message_id, forward_id, title, nodes, meta_text)
                return message_id
            case "unknown":
                LOGGER.warning(
                    "forward to {} was not confirmed ({}) and the history can't tell; counting it as sent",
                    target,
                    outcome,
                )
                return None
            case "absent" if any(map(_has_picture, nodes)):
                # Its pictures may still be uploading (QQ has no overall limit on that): a text copy now could be
                # followed by the forward.
                LOGGER.warning(
                    "forward to {} with pictures was not confirmed ({}) and isn't in the history yet; "
                    "counting it as sent",
                    target,
                    outcome,
                )
                return None
            case "absent":
                LOGGER.warning(
                    "forward to {} was not confirmed ({}) and isn't in the history, sending the answer as text",
                    target,
                    outcome,
                )
    return await send_text(
        qq,
        group_id=group_id,
        user_id=user_id,
        reply_to=None,
        text=reply_text(reply, cfg),
        self_id=self_id,
        nickname=nickname,
    )


async def _stored_nodes(nodes: list[Node], meta_text: str | None) -> list[ForwardNodeData]:
    """What our message record keeps of a sent forward: its nodes stamped with the send time, each picture as an
    image segment naming our kept copy of it (``blob``; no base64 in the message log), so a later expand_forward
    hands the pictures to the model as ``img#N`` handles; "[图片]" when they couldn't be kept. No metadata node (it
    describes the run, not the answer, so expand_forward must not hand it to the model as content)."""
    sent = int(datetime.now(UTC).timestamp())
    meta = [seg.text(meta_text)] if meta_text else None
    shown = [s for n in nodes for s in n.segments if s["type"] == "image"]
    pictures = [base64.b64decode(str(s["data"]["uri"]).removeprefix("base64://")) for s in shown]
    kept = await keep_pictures(pictures) if pictures else []
    blobs = iter(kept or [""] * len(shown))

    def stored(s: Segment) -> Segment:
        if s["type"] != "image":
            return s
        blob = next(blobs)
        return own_image(blob) if blob else seg.text("[图片]")

    return [
        {"user_id": n.user_id, "name": n.name, "time": sent, "segments": [stored(s) for s in n.segments]}
        for n in nodes
        if n.segments != meta
    ]
