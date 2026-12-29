"""The pictures members sent, searchable by content (``yggdrasil.domain.gallery``)."""

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import ForeignKey, Identity, Index, LargeBinary, PrimaryKeyConstraint, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, deferred, mapped_column

from yggdrasil.core.db.base import EMBED_DIM, Base


class ChatImage(Base):
    """One distinct picture, identified by the content sha1 QQ embeds in the NT file id (``image.sha1``)."""

    __tablename__ = "chat_images"
    __table_args__ = (UniqueConstraint("sha1"), Index("ix_chat_images_status", "status"))

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    sha1: Mapped[str] = mapped_column(Text)
    # The newest sighting's: ``ref`` gets a fresh link for as long as QQ keeps the file (about 30 days).
    ref: Mapped[str] = mapped_column(Text, default="")
    url: Mapped[str] = mapped_column(Text, default="")
    # pending -> cached -> evicted (the cache was full), or failed (see ``error``); a new sighting makes the last two
    # pending again. sticker: ``sticker_blobs`` keeps the original, so there is nothing to cache.
    status: Mapped[str] = mapped_column(Text, default="pending")
    error: Mapped[str] = mapped_column(Text, default="")
    attempts: Mapped[int] = mapped_column(default=0)
    retry_at: Mapped[datetime | None]
    width: Mapped[int | None]
    height: Mapped[int | None]
    frames: Mapped[int | None]  # > 1: animated, cached as one sheet of sampled frames
    first_seen: Mapped[datetime]
    last_seen: Mapped[datetime]
    # The model last asked for a vector. With no ``embedding`` next to it, it could not read the picture.
    embed_model: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[Any | None] = deferred(mapped_column(HALFVEC(EMBED_DIM)))


class ChatImageBlob(Base):
    """The cached copy of a picture, shrunk (``gallery.pictures.shrink``); the oldest go when the cache is full."""

    __tablename__ = "chat_image_blobs"

    image_id: Mapped[int] = mapped_column(ForeignKey("chat_images.id", ondelete="CASCADE"), primary_key=True)
    size: Mapped[int]
    data: Mapped[bytes] = mapped_column(LargeBinary)


class ChatImageSighting(Base):
    """A message that carried the picture. ``messages`` is partitioned and its writer never sees row ids, so the
    message is named by what identifies it there: group, QQ id and send time."""

    __tablename__ = "chat_image_sightings"
    __table_args__ = (
        PrimaryKeyConstraint("image_id", "group_id", "qq_message_id", "sent_at"),
        Index("ix_chat_image_sightings_group", "group_id", "image_id"),
    )

    image_id: Mapped[int] = mapped_column(ForeignKey("chat_images.id", ondelete="CASCADE"))
    group_id: Mapped[int]
    qq_message_id: Mapped[int]
    sent_at: Mapped[datetime]
    sticker: Mapped[bool]  # sent as a sticker (QQ "表情"), not as a photo
