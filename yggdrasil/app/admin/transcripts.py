"""Transcripts for the console: the stored conversation plus what the pipeline did around it, ready to render.

``build`` merges events (moderation verdicts, the final outcome) into the entries by time, resolves a ``src`` for
every image and market face of the QQ messages it shows (the bytes the run kept, the bot's own sent picture, a
stored sticker, QQ's market face CDN, else the original QQ link), names QQ faces, and falls back to a few synthetic
entries for runs recorded before transcripts existed.
"""

import copy
import json
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, TypeAdapter, ValidationError
from sqlalchemy import select, tuple_

from yggdrasil.core.audit import not_found
from yggdrasil.core.db.models import Sticker, StickerBlob, Transcript
from yggdrasil.core.db.session import get_session
from yggdrasil.core.schema import BotReply, OpsReply, reply_json
from yggdrasil.domain.stickers.collect import sighting
from yggdrasil.domain.transcript import store
from yggdrasil.domain.transcript.notes import image_key
from yggdrasil.domain.transcript.schema import (
    Entry,
    OutputPart,
    Part,
    QQContextDisplay,
    QQForwardDisplay,
    QQMessage,
    TextPart,
    ToolCallPart,
)
from yggdrasil.qq import faces

router = APIRouter(prefix="/transcripts", tags=["transcripts"])

BLOB_URL = "/api/transcripts/blobs/{}"
STICKER_URL = "/api/stickers/{}/image"
_REPLY: TypeAdapter[BotReply | OpsReply] = TypeAdapter(BotReply | OpsReply)


class BotOut(BaseModel):
    user_id: int
    name: str


class AppOut(BaseModel):
    version: str  # the release tag of the build that ran it ("dev" outside a release image)
    host: str  # the pod


class TranscriptOut(BaseModel):
    available: bool  # False: nothing was recorded (the run predates transcripts); entries are a stand-in
    source: str
    content: Literal["full", "metadata"]
    live: bool = False  # the run is still going; poll for more
    entries: list[Entry]
    messages: dict[str, QQMessage] = {}  # QQ message snapshots by messages.id, image segments with ``src``
    names: dict[str, str] = {}  # latest group card by QQ number, for @mentions and senders
    bot: BotOut | None = None  # the bot's QQ number and persona name when the run recorded them
    app: AppOut | None = None  # the build and pod that ran it, when the run recorded them (v0.10.26 on)
    updated_at: datetime | None = None


def _market_face_src(data: dict[str, Any]) -> str | None:
    if url := data.get("url"):
        return str(url)
    emoji = str(data.get("emoji_id") or "")
    return f"https://gxh.vip.qq.com/club/item/parcel/item/{emoji[:2]}/{emoji}/raw300.gif" if emoji else None


async def _stickers(segments: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    """Stored custom stickers among these segments: ``(kind, ref) -> sticker id`` (only those with an image)."""
    keys = {(s.kind, s.ref) for seg in segments if (s := sighting(seg)) is not None and s.kind == "image"}
    if not keys:
        return {}
    async with get_session() as session:
        rows = await session.execute(
            select(Sticker.kind, Sticker.ref, Sticker.id)
            .join(StickerBlob, StickerBlob.sticker_id == Sticker.id)
            .where(tuple_(Sticker.kind, Sticker.ref).in_(keys))
        )
        return {(k, r): i for k, r, i in rows.all()}


class _Sources:
    def __init__(self, image_keys: dict[str, str], stickers: dict[tuple[str, str], int]) -> None:
        self._keys, self._stickers = image_keys, stickers

    def segments(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = copy.deepcopy(segments)
        for seg in out:
            data = seg.get("data")
            if not isinstance(data, dict):
                continue
            match seg.get("type"):
                case "market_face":
                    data["src"] = _market_face_src(data)
                case "face":
                    data["name"] = faces.name(str(data.get("face_id", "")))
                case "image":
                    key = image_key(data)
                    s = sighting(seg)
                    if key and key in self._keys:
                        data["src"] = BLOB_URL.format(self._keys[key])
                    elif blob := data.get("blob"):
                        data["src"] = BLOB_URL.format(blob)
                    elif s is not None and (sid := self._stickers.get((s.kind, s.ref))) is not None:
                        data["src"] = STICKER_URL.format(sid)
                    else:
                        data["src"] = data.get("url")
                case "forward":
                    for node in data.get("nodes") or []:
                        if isinstance(node, dict) and isinstance(node.get("segments"), list):
                            node["segments"] = self.segments(node["segments"])
        return out

    def message(self, m: QQMessage) -> QQMessage:
        return m.model_copy(update={"segments": self.segments(m.segments)})


def _merge(items: list[Entry], events: list[Entry]) -> list[Entry]:
    """Insert each event before the first entry that happened after it (events without a time go last)."""
    out = list(items)
    for event in sorted(events, key=lambda e: (e.at is None, e.at or datetime.min)):
        idx = len(out)
        if event.at is not None:
            idx = next((i for i, e in enumerate(out) if e.at is not None and e.at > event.at), len(out))
        out.insert(idx, event)
    return out


def _mark_output(items: list[Entry]) -> None:
    """Show the run's answer as an answer when the model returned it as text.

    In pydantic-ai's native and prompted output modes the model writes the structured output as the text of its last
    response instead of calling ``final_result``. Every transcribed pydantic-ai agent answers with a ``BotReply`` or
    ``OpsReply``, so a last response with no tool calls whose text is such an object is that answer.
    """
    last = next((e for e in reversed(items) if e.kind == "assistant"), None)
    if last is None or any(isinstance(p, ToolCallPart) for p in last.parts):
        return
    texts = [p for p in last.parts if isinstance(p, TextPart)]
    if not texts or any(p.text is None for p in texts):  # metadata mode: nothing to read
        return
    raw = "".join(p.text or "" for p in texts).strip()
    if raw.startswith("```"):  # prompted output may fence the JSON
        raw = raw.strip("`").removeprefix("json").strip()
    body = reply_json(raw)
    try:
        value = json.loads(body)
        _REPLY.validate_python(value)
    except (ValueError, ValidationError):
        return
    parts: list[Part] = [p for p in last.parts if not isinstance(p, TextPart)]
    if before := raw[: len(raw) - len(body)].strip():  # what the run dropped (agent.repair) stays in sight
        parts.append(TextPart(text=before, chars=len(before)))
    parts.append(OutputPart(value=value, chars=sum(p.chars for p in texts)))
    last.parts = parts


async def build(
    row: Transcript | None, *, events: list[Entry], fallback: list[Entry], live: bool = False
) -> TranscriptOut:
    if row is None:
        return TranscriptOut(
            available=False, source="none", content="full", live=live, entries=_merge(fallback, events)
        )
    items = [Entry.model_validate(e) for e in row.entries]
    if row.source == "pydantic-ai":
        _mark_output(items)
    context = row.context or {}
    messages = {k: QQMessage.model_validate(v) for k, v in (context.get("messages") or {}).items()}
    # Every QQ message the page will show, for one sticker lookup.
    shown: list[list[dict[str, Any]]] = [m.segments for m in messages.values()]
    for e in items:
        if isinstance(e.display, QQContextDisplay):
            shown += [m.segments for m in (e.display.trigger, e.display.quoted, *e.display.chain) if m is not None]
        elif isinstance(e.display, QQForwardDisplay):
            shown += [n.segments for n in e.display.nodes]
    sources = _Sources(context.get("image_keys") or {}, await _stickers([s for segs in shown for s in segs]))
    for e in items:
        if isinstance(e.display, QQContextDisplay):
            d = e.display
            e.display = d.model_copy(
                update={
                    "trigger": sources.message(d.trigger) if d.trigger else None,
                    "quoted": sources.message(d.quoted) if d.quoted else None,
                    "chain": [sources.message(m) for m in d.chain],
                }
            )
        elif isinstance(e.display, QQForwardDisplay):
            for node in e.display.nodes:
                node.segments = sources.segments(node.segments)
    return TranscriptOut(
        available=True,
        source=row.source,
        content="metadata" if row.content == "metadata" else "full",
        live=live,
        entries=_merge(items, events),
        messages={k: sources.message(m) for k, m in messages.items()},
        names=context.get("names") or {},
        bot=BotOut.model_validate(context["bot"]) if context.get("bot") else None,
        app=AppOut.model_validate(context["app"]) if context.get("app") else None,
        updated_at=row.updated_at,
    )


@router.get("/blobs/{sha256}", response_class=Response, responses={200: {"content": {"image/*": {}}}})
async def transcript_blob(sha256: str) -> Response:
    found = await store.blob(sha256)
    if found is None:
        raise not_found("图片")
    return Response(
        found.data, media_type=found.mime, headers={"Cache-Control": "private, max-age=31536000, immutable"}
    )
