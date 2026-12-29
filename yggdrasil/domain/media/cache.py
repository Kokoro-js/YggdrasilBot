"""The bot's own copies of pictures members sent, for when QQ no longer has them."""

from sqlalchemy import func, select

from yggdrasil.core.db.models import ChatImage, ChatImageBlob, Sticker, StickerBlob
from yggdrasil.core.db.session import get_session


async def cached(sha1: str) -> bytes | None:
    """The picture with this content sha1: a sticker's original, else the shrunk copy ``gallery`` cached (an animation
    as one sheet of sampled frames). None when neither is there (any more)."""
    if not sha1:
        return None
    sticker = select(StickerBlob.data).join(Sticker).where(Sticker.kind == "image", Sticker.ref == sha1)
    copy = select(ChatImageBlob.data).join(ChatImage).where(ChatImage.sha1 == sha1)
    async with get_session() as session:
        return await session.scalar(select(func.coalesce(sticker.scalar_subquery(), copy.scalar_subquery())))
