"""store sticker pictures once

Transcripts kept their own copy of every sticker they showed (435 pictures, 159 MB on 2026-12-26). The index finds
the original in ``sticker_blobs`` by the content hash transcripts already use, so the copies can go.

Revision ID: a7c2e5b8d193
Revises: b4f1d7e9a2c5
Create Date: 2026-12-26 08:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7c2e5b8d193"
down_revision: str | Sequence[str] | None = "b4f1d7e9a2c5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index("ix_sticker_blobs_sha256", "sticker_blobs", [sa.text("encode(sha256(data), 'hex')")])
    op.execute("DELETE FROM transcript_blobs t USING sticker_blobs s WHERE t.sha256 = encode(sha256(s.data), 'hex')")


def downgrade() -> None:
    # Which stickers a transcript shows is not recorded apart from the transcripts: copy them all back.
    op.execute(
        "INSERT INTO transcript_blobs (sha256, mime, size, data) "
        "SELECT encode(sha256(b.data), 'hex'), s.mime, octet_length(b.data), b.data "
        "FROM sticker_blobs b JOIN stickers s ON s.id = b.sticker_id ON CONFLICT DO NOTHING"
    )
    op.drop_index("ix_sticker_blobs_sha256", "sticker_blobs")
