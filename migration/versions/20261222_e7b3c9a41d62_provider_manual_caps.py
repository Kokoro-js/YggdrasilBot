"""provider manual caps

``manual_caps``: capabilities typed in the console for one model of a provider. They win over its alias, the
provider's own /models and models.dev.

Revision ID: e7b3c9a41d62
Revises: d5e2a8b37f14
Create Date: 2026-12-22 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e7b3c9a41d62"
down_revision: str | Sequence[str] | None = "d5e2a8b37f14"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("providers", sa.Column("manual_caps", postgresql.JSONB(), server_default="{}", nullable=False))


def downgrade() -> None:
    op.drop_column("providers", "manual_caps")
