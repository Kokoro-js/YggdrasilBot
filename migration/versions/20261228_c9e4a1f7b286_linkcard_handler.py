"""rename the xcard handler to linkcard

``xgg`` makes cards of more sites than X. Its prompt is renamed with it, so an edited one stays in use.

Revision ID: c9e4a1f7b286
Revises: a7c2e5b8d193
Create Date: 2026-12-28 10:30:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "c9e4a1f7b286"
down_revision: str | Sequence[str] | None = "a7c2e5b8d193"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _rename(old: str, new: str) -> None:
    for table in ("command_triggers", "invocations"):
        op.execute(f"UPDATE {table} SET handler = '{new}' WHERE handler = '{old}'")
    for table in ("prompts", "prompt_versions"):
        op.execute(f"UPDATE {table} SET key = '{new}_translate' WHERE key = '{old}_translate'")


def upgrade() -> None:
    _rename("xcard", "linkcard")


def downgrade() -> None:
    _rename("linkcard", "xcard")
