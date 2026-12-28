"""The card as HTML for the render service, and the pictures it shows."""

import asyncio
import base64
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape
from PIL import Image, ImageOps

from yggdrasil.core.log import LOGGER
from yggdrasil.media import IMAGE_MAX_DOWNLOAD, download
from yggdrasil.tools import x
from yggdrasil.xcard.content import Content

_PHOTO_SIDE = 1200  # the card is 1200 device pixels wide
_AVATAR_SIDE = 96
_URL_CHARS = 36
_MARKED = re.compile(r"https?://[^\s<>\"'，。！？、）」』]+|(?<![\w@/])@\w{1,15}|(?<![\w#&/])#\w+")

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


@dataclass(slots=True)
class Pictures:
    """JPEGs, by the post's position in ``Content.entries()``; None where one did not load."""

    avatars: list[bytes | None] = field(default_factory=list)
    photos: list[list[bytes | None]] = field(default_factory=list)


async def load_pictures(content: Content) -> Pictures:
    entries = content.entries()
    avatars = await asyncio.gather(*(_jpeg(e.post.avatar, _AVATAR_SIDE) for e in entries))
    photos = await asyncio.gather(
        *(asyncio.gather(*(_jpeg(m.url, _PHOTO_SIDE) for m in e.photos)) for e in entries),
    )
    return Pictures(list(avatars), [list(p) for p in photos])


async def _jpeg(url: str, side: int) -> bytes | None:
    if not url:
        return None
    try:
        data = await download(url, IMAGE_MAX_DOWNLOAD, guarded=True)
        return await asyncio.to_thread(_shrink, data, side)
    except Exception as e:
        LOGGER.warning("x card picture {} failed: {!r}", url, e)
        return None


def _shrink(data: bytes, side: int) -> bytes:
    with Image.open(io.BytesIO(data)) as img:
        picture = ImageOps.exif_transpose(img).convert("RGBA")
    picture.thumbnail((side, side * 2))
    flat = Image.new("RGB", picture.size, "white")
    flat.paste(picture, mask=picture.getchannel("A"))
    out = io.BytesIO()
    flat.save(out, "JPEG", quality=88)
    return out.getvalue()


def _src(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def _marked(text: str) -> Markup:
    """``text`` escaped, with its links (shortened), mentions and hashtags coloured as X does."""
    out, end = Markup(), 0
    for m in _MARKED.finditer(text):
        shown = m.group()
        if shown.startswith("http"):
            shown = re.sub(r"^https?://(www\.)?", "", shown)
            shown = shown if len(shown) <= _URL_CHARS else shown[:_URL_CHARS] + "…"
        out += escape(text[end : m.start()]) + Markup('<span class="link">{}</span>').format(shown)
        end = m.end()
    return out + escape(text[end:])


def _clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


_env.filters |= {"src": _src, "marked": _marked, "clock": _clock, "count": x.count, "when": x.when}


def page(content: Content, pictures: Pictures, bot_name: str) -> str:
    """The card's HTML: template, style and pictures in one string."""
    entries = content.entries()
    shown = {
        id(e): {"avatar": avatar, "photos": photos}
        for e, avatar, photos in zip(entries, pictures.avatars, pictures.photos, strict=True)
    }
    return _env.get_template("card.html.j2").render(card=content, pictures=lambda e: shown[id(e)], bot_name=bot_name)
