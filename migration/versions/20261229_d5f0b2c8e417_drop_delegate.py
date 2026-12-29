"""drop what the background coding agent left

``delegate`` is gone: its model route, its two prompts and its settings (saving a document that still names one of them
would be refused). The archived jobs and their transcripts stay.

Revision ID: d5f0b2c8e417
Revises: c9e4a1f7b286
Create Date: 2026-12-29 01:30:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "d5f0b2c8e417"
down_revision: str | Sequence[str] | None = "c9e4a1f7b286"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SETTINGS = (
    "sandbox_delegate",
    "sandbox_job_agent_min",
    "sandbox_job_max_input_tokens",
    "sandbox_job_max_output_tokens",
)


def upgrade() -> None:
    op.execute("DELETE FROM task_routes WHERE task = 'agent'")
    for table in ("prompts", "prompt_versions"):
        op.execute(f"DELETE FROM {table} WHERE key IN ('job_rules', 'job_wrap_up')")
    for table, column in (("settings", "value"), ("groups", "settings")):
        without = " ".join(f"#- '{{tools,{name}}}'" for name in _SETTINGS)
        op.execute(f"UPDATE {table} SET {column} = {column} {without} WHERE {column} -> 'tools' IS NOT NULL")


def downgrade() -> None:
    """The settings have defaults; the route has to be set again."""
