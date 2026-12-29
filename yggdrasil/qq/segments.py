"""The bot's own QQ message segment schema: what ``messages.segments`` stores and every reader understands.

A message is a list of ``{"type": ..., "data": {...}}`` dicts. Names and structure follow Milky's incoming segments
(https://milky.ntqqrev.org/struct/IncomingSegment); each protocol backend (``qq.milky``, ``qq.onebot``) translates
to and from this schema, so nothing outside ``yggdrasil.qq`` sees a protocol's own shapes. The ``data`` of each type:

- ``text``: text
- ``mention``: user_id (int), name (without the leading "@"; "" when the protocol didn't say)
- ``mention_all``: nothing
- ``face``: face_id (str), is_large
- ``reply``: message_id (int), the protocol's own id of the quoted message (``qq_message_id``): a seq under Milky and
  a hash under OneBot
- ``image``: ref (the protocol's handle to refresh ``url``, see ``QQ.media_url``; "" when there is none), url (may have
  expired), summary (QQ's preview text: "[图片]", "[动画表情]", ...), sticker (a custom sticker, not a photo), sha1 (the
  content hash QQ embeds in the NT file id, lowercase hex, the same under every protocol; "" when unknown). Ours only:
  blob (sha256 of a picture the bot sent, kept in ``transcript_blobs``), card (what a picture the bot rendered shows,
  see ``delivery.send.send_image``)
- ``record``, ``video``: ref, url, duration (seconds; 0 when unknown)
- ``file``: file_id, file_name, file_size, file_hash (TriSHA1, private files only: Milky needs it for the link)
- ``forward``: forward_id ("" when unknown: a forward we sent that QQ didn't confirm), title, preview (list of str),
  summary. Ours only: nodes (``ForwardNodeData``: the content of a forward the bot sent, pictures by ``blob``)
- ``market_face``: emoji_package_id (int), emoji_id, key, summary, url
- ``light_app``: app_name, json_payload
- ``xml``: service_id (int), xml_payload
- ``markdown``: content

Types with no counterpart here (OneBot ``poke``/``dice``/``rps``) become ``text`` placeholders; content-free ones
(``inline_keyboard``) are dropped.
"""

from typing import Any, TypedDict

type Segment = dict[str, Any]


class ForwardNodeData(TypedDict):
    user_id: int  # 0 when the protocol didn't say
    name: str
    time: int  # unix seconds
    segments: list[Segment]


# --- outgoing ---------------------------------------------------------------------------------------------------
# What the bot sends: text, mention, reply and image (``uri`` instead of ``ref``/``url``); forwards go through
# ``QQ.send_forward`` with ``Node``s. Backends translate these, like the incoming ones.


def text(content: str) -> Segment:
    return {"type": "text", "data": {"text": content}}


def mention(user_id: int) -> Segment:
    return {"type": "mention", "data": {"user_id": user_id, "name": ""}}


def reply(message_id: int) -> Segment:
    return {"type": "reply", "data": {"message_id": message_id}}


def image(uri: str, *, sticker: bool = False) -> Segment:
    """``uri``: ``base64://...``, ``http(s)://...`` or ``file://...``; ``sticker`` sends it as a sticker (QQ shows
    it small, like a 表情)."""
    return {"type": "image", "data": {"uri": uri, "sticker": sticker}}
