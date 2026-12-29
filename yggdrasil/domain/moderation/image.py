"""Image moderation for pictures the bot sends: the images a reply embeds (workspace ``show()``, chat and web
pictures; rendered pages are not checked), a finished job's pictures and generated images
(``agent.tools.images.screen_image``).

There is no dedicated image guard model: the ``vision`` route classifies the image with a strict prompt.
Fails closed: any error or unparsable answer counts as unsafe.
"""

import asyncio
import re
from dataclasses import dataclass

from yggdrasil.core.log import LOGGER
from yggdrasil.core.prompts import render
from yggdrasil.domain.media import model_image
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.side import side_call
from yggdrasil.llm.registry import chat_model

_ANSWER = re.compile(r"^\s*(SAFE|UNSAFE)\b\s*:?\s*([a-z_]*)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ImageVerdict:
    safe: bool
    category: str = ""  # sexual | gore | extremism | personal_data | error
    model: str = ""  # route label, for token accounting ("" when no model was called)
    input_tokens: int = 0
    output_tokens: int = 0


def parse_answer(text: str) -> tuple[bool, str]:
    """``SAFE`` -> (True, ""); ``UNSAFE: gore`` -> (False, "gore"); anything else is unsafe ("error")."""
    m = _ANSWER.match(text)
    if m is None:
        return False, "error"
    if m.group(1).upper() == "SAFE":
        return True, ""
    return False, m.group(2).lower() or "unspecified"


async def check_image(blob: bytes, notes: TraceNotes, call_id: str | None) -> ImageVerdict:
    """The verdict on ``blob``; the call goes into the run's record (``notes``), on tool call ``call_id`` if any."""
    try:
        resolved = chat_model("vision")
    except Exception as e:
        LOGGER.warning("image moderation unavailable: {}", e)
        return ImageVerdict(False, "error")
    try:
        image = await asyncio.to_thread(model_image, blob)  # an animation is checked frame by frame
        content = [f"审核这张图片。{image.note}", image.content]
        result = await side_call(
            resolved, "image_moderation", content, notes, call_id, instructions=render("image_moderation")
        )
    except Exception as e:
        LOGGER.warning("image moderation failed: {}", e)
        return ImageVerdict(False, "error", resolved.label)
    safe, category = parse_answer(result.output)
    if category == "error":
        LOGGER.warning("image moderation gave no verdict: {!r}", result.output[:200])
    return ImageVerdict(safe, category, resolved.label, result.usage.input_tokens, result.usage.output_tokens)
