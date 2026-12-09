"""Image moderation for pictures the bot sends: the images a reply embeds (workspace ``show()``, chat and web
pictures; rendered pages are not checked), a finished job's pictures and generated images
(``agent.tools.images.screen_image``).

There is no dedicated image guard model: the ``vision`` route classifies the image with a strict prompt.
Fails closed: any error or unparsable answer counts as unsafe.
"""

import asyncio
import re
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent

from yggdrasil.agent.media import model_image
from yggdrasil.core.log import LOGGER
from yggdrasil.llm.registry import chat_model
from yggdrasil.llm.streaming import drain_events
from yggdrasil.prompts import render
from yggdrasil.transcript.capture import TranscriptRecorder

_ANSWER = re.compile(r"^\s*(SAFE|UNSAFE)\b\s*:?\s*([a-z_]*)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ImageVerdict:
    safe: bool
    category: str = ""  # sexual | gore | extremism | personal_data | error
    model: str = ""  # route label, for token accounting ("" when no model was called)
    input_tokens: int = 0
    output_tokens: int = 0
    # The ``TranscriptRecorder`` that watched the call, for whoever keeps a record of the run it was made for.
    record: Any = None


def parse_answer(text: str) -> tuple[bool, str]:
    """``SAFE`` -> (True, ""); ``UNSAFE: gore`` -> (False, "gore"); anything else is unsafe ("error")."""
    m = _ANSWER.match(text)
    if m is None:
        return False, "error"
    if m.group(1).upper() == "SAFE":
        return True, ""
    return False, m.group(2).lower() or "unspecified"


async def check_image(blob: bytes) -> ImageVerdict:
    try:
        resolved = chat_model("vision")
    except Exception as e:
        LOGGER.warning("image moderation unavailable: {}", e)
        return ImageVerdict(False, "error")
    recorder = TranscriptRecorder()
    try:
        image = await asyncio.to_thread(model_image, blob)  # an animation is checked frame by frame
        agent = Agent(
            resolved.model, instructions=render("image_moderation"), name="image_moderation", capabilities=[recorder]
        )
        result = await agent.run(
            [f"审核这张图片。{image.note}", image.content],
            model_settings=resolved.settings,
            event_stream_handler=drain_events,
        )
    except Exception as e:
        LOGGER.warning("image moderation failed: {}", e)
        return ImageVerdict(False, "error", resolved.label, record=recorder)
    usage = result.usage
    safe, category = parse_answer(result.output)
    if category == "error":
        LOGGER.warning("image moderation gave no verdict: {!r}", result.output[:200])
    return ImageVerdict(
        safe, category, resolved.label, usage.input_tokens or 0, usage.output_tokens or 0, record=recorder
    )
