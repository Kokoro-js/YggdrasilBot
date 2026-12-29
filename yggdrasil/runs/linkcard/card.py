"""The card as HTML for the render service, and the pictures it shows."""

import asyncio
import base64
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape
from PIL import Image, ImageOps

from yggdrasil.core.log import LOGGER
from yggdrasil.domain.media import IMAGE_MAX_DOWNLOAD, download
from yggdrasil.runs.linkcard.content import Content
from yggdrasil.tools.shapes import fmt_duration

_PHOTO_SIDE = 1200  # the card is 1200 device pixels wide
_AVATAR_SIDE = 96
_URL_CHARS = 36
_MARKED = re.compile(r"https?://[^\s<>\"'，。！？、（）」』]+|(?<![\w@/])@[\w-]{1,30}|#\w+#|(?<![\w#&/])#\w+")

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
    site = urljoin(content.main.post.url, "/")  # Weibo's picture host answers 403 without it
    avatars = await asyncio.gather(*(_jpeg(e.post.avatar, _AVATAR_SIDE, site) for e in entries))
    photos = await asyncio.gather(
        *(asyncio.gather(*(_jpeg(m.url, _PHOTO_SIDE, site) for m in e.photos)) for e in entries),
    )
    return Pictures(list(avatars), [list(p) for p in photos])


async def _jpeg(url: str, side: int, referer: str) -> bytes | None:
    if not url:
        return None
    try:
        data = await download(url, IMAGE_MAX_DOWNLOAD, guarded=True, referer=referer)
        return await asyncio.to_thread(_shrink, data, side)
    except Exception as e:
        LOGGER.warning("card picture {} failed: {!r}", url, e)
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
    """``text`` escaped, with its links (shortened), mentions and hashtags coloured."""
    out, end = Markup(), 0
    for m in _MARKED.finditer(text):
        shown = m.group()
        if shown.startswith("http"):
            shown = re.sub(r"^https?://(www\.)?", "", shown)
            shown = shown if len(shown) <= _URL_CHARS else shown[:_URL_CHARS] + "…"
        out += escape(text[end : m.start()]) + Markup('<span class="link">{}</span>').format(shown)
        end = m.end()
    return out + escape(text[end:])


_env.filters |= {"src": _src, "marked": _marked, "clock": lambda seconds: fmt_duration(round(seconds))}


def page(content: Content, pictures: Pictures, bot_name: str) -> str:
    """The card's HTML: template, style and pictures in one string."""
    entries = content.entries()
    shown = {
        # No model has seen the avatar of a post it refused.
        id(e): {"avatar": avatar if not e.withheld else None, "photos": photos}
        for e, avatar, photos in zip(entries, pictures.avatars, pictures.photos, strict=True)
    }
    return _env.get_template("card.html.j2").render(card=content, pictures=lambda e: shown[id(e)], bot_name=bot_name)
