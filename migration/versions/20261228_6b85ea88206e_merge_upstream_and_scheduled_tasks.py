"""merge upstream and scheduled tasks

Revision ID: 6b85ea88206e
Revises: f4a9c2e71b30, a7c2e5b8d193
Create Date: 2026-12-28 16:54:33.417051
"""

from collections.abc import Sequence

revision: str = "6b85ea88206e"
down_revision: str | Sequence[str] | None = ("f4a9c2e71b30", "a7c2e5b8d193")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
