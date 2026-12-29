"""Pictures made smaller, for the cache and for the embedding model. CPU-bound: call these in a thread."""

import io
from dataclasses import dataclass

from PIL import Image, ImageOps

from yggdrasil.domain.media import model_image

# 150 photos of the prod groups (2026-12-22): 392 KB as sent, 62 KB like this.
_CACHE_MAX_SIDE = 1568
_CACHE_QUALITY = 85
# The model counts every picture as 256 tokens whatever its size; retrieval was measured on this one.
_EMBED_MAX_SIDE = 768
_EMBED_QUALITY = 88


class Unreadable(ValueError):
    """Not a picture Pillow can decode."""


@dataclass(frozen=True, slots=True)
class Copy:
    data: bytes
    width: int  # of the original
    height: int
    frames: int


def _scaled(blob: bytes, side: int) -> Image.Image:
    with Image.open(io.BytesIO(blob)) as img:
        out = ImageOps.exif_transpose(img)
        out.thumbnail((side, side), Image.Resampling.LANCZOS)
        return out.convert("RGBA")


def _still(blob: bytes) -> tuple[bytes, int, int, int]:
    """``blob`` (an animation as one sheet of sampled frames), and the original's width, height and frame count."""
    with Image.open(io.BytesIO(blob)) as img:
        width, height = img.size
        frames = int(getattr(img, "n_frames", 1))
    return (model_image(blob).data if frames > 1 else blob), width, height, frames


def shrink(blob: bytes) -> Copy:
    """The copy the cache keeps: WebP of at most ``_CACHE_MAX_SIDE``. Raises ``Unreadable``."""
    try:
        still, width, height, frames = _still(blob)
        out = io.BytesIO()
        _scaled(still, _CACHE_MAX_SIDE).save(out, "WEBP", quality=_CACHE_QUALITY)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise Unreadable(str(e)) from e
    return Copy(out.getvalue(), width, height, frames)


def for_embedding(blob: bytes) -> bytes:
    """The JPEG the embedding model gets, on white where the picture is transparent. Raises ``Unreadable``."""
    try:
        img = _scaled(_still(blob)[0], _EMBED_MAX_SIDE)
        flat = Image.new("RGB", img.size, "white")
        flat.paste(img, mask=img.getchannel("A"))
        out = io.BytesIO()
        flat.save(out, "JPEG", quality=_EMBED_QUALITY)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise Unreadable(str(e)) from e
    return out.getvalue()
