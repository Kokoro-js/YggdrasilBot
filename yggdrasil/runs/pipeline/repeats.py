"""Repeated tldr requests: the same target asked for again within ``ratelimit.repeat_window_s`` is answered once.

People ask twice: two members reply "tldr" to the same message a second apart, or someone pastes the same link
again a minute later. A tldr depends only on its target and focus words, so the answer already in the chat serves
the repeat too. Chat requests are never repeats: an answer is a conversation with its asker.
"""

import hashlib

from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.normalize import normalize


def key(incoming: Incoming, resolved: Resolved, handler: str, request_text: str) -> str | None:
    """A tldr request's identity: its group, the quoted message and the words after the keyword (a link, or what
    to focus on). None for a request that is never a repeat: a bare "tldr", whose target (the recent chat) moves
    on, or one with attachments, whose placeholders don't tell two images apart.
    """
    if handler != "tldr" or incoming.group_id is None:
        return None
    if normalize(incoming.segments).attachments:
        return None
    words = " ".join(request_text.split())  # no casefold: short links and video ids differ by case alone
    reply = incoming.reply if resolved.target in ("quoted_or_self", "quoted") else None  # as context.target_message
    target = str(reply.message_id) if reply is not None else ""
    if not target and not words:
        return None
    return f"ygg:repeat:{incoming.group_id}:{target}:{hashlib.blake2b(words.encode(), digest_size=16).hexdigest()}"
