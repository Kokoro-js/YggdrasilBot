"""profile since

Only what a member said after ``user_profiles.since`` feeds their profile. Set when the profile is forgotten and when
the member comes back from an opt-out; the row is kept then, so the opt-out and this survive.

Revision ID: d5e2a8b37f14
Revises: c81f5d0a6e27
Create Date: 2026-12-11 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d5e2a8b37f14"
down_revision: str | Sequence[str] | None = "c81f5d0a6e27"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("user_profiles", sa.Column("since", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("user_profiles", "since")
