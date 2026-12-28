"""chat images

``chat_images``: every distinct picture members sent, with its vector; ``chat_image_blobs``: the size-capped cache of
the pictures; ``chat_image_sightings``: the messages that carried them. ``cli images-backfill`` fills them from the
messages stored before.

Revision ID: b4f1d7e9a2c5
Revises: e7b3c9a41d62
Create Date: 2026-12-23 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import HALFVEC

revision: str = "b4f1d7e9a2c5"
down_revision: str | Sequence[str] | None = "e7b3c9a41d62"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chat_images",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("sha1", sa.Text(), nullable=False),
        sa.Column("ref", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("attempts", sa.BigInteger(), nullable=False),
        sa.Column("retry_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("width", sa.BigInteger(), nullable=True),
        sa.Column("height", sa.BigInteger(), nullable=True),
        sa.Column("frames", sa.BigInteger(), nullable=True),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("embed_model", sa.Text(), nullable=False),
        sa.Column("embedding", HALFVEC(1024), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_chat_images"),
        sa.UniqueConstraint("sha1", name="uq_chat_images_sha1"),
    )
    op.create_index("ix_chat_images_status", "chat_images", ["status"])
    op.create_table(
        "chat_image_blobs",
        sa.Column("image_id", sa.BigInteger(), nullable=False),
        sa.Column("size", sa.BigInteger(), nullable=False),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(
            ["image_id"], ["chat_images.id"], name="fk_chat_image_blobs_image_id_chat_images", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("image_id", name="pk_chat_image_blobs"),
    )
    op.create_table(
        "chat_image_sightings",
        sa.Column("image_id", sa.BigInteger(), nullable=False),
        sa.Column("group_id", sa.BigInteger(), nullable=False),
        sa.Column("qq_message_id", sa.BigInteger(), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sticker", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(
            ["image_id"], ["chat_images.id"], name="fk_chat_image_sightings_image_id_chat_images", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("image_id", "group_id", "qq_message_id", "sent_at", name="pk_chat_image_sightings"),
    )
    op.create_index("ix_chat_image_sightings_group", "chat_image_sightings", ["group_id", "image_id"])


def downgrade() -> None:
    op.drop_table("chat_image_sightings")
    op.drop_table("chat_image_blobs")
    op.drop_table("chat_images")
