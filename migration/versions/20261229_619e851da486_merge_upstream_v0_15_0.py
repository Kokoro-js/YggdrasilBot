"""merge upstream v0.15.0

Revision ID: 619e851da486
Revises: 6b85ea88206e, d5f0b2c8e417
Create Date: 2026-12-29 11:44:50.070104
"""

from collections.abc import Sequence

revision: str = "619e851da486"
down_revision: str | Sequence[str] | None = ("6b85ea88206e", "d5f0b2c8e417")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
