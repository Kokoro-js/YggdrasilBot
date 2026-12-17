"""scheduled_tasks

One-shot scheduled reminders and delayed AI follow-ups created by the chat agent's ``schedule`` skill.

Revision ID: f4a9c2e71b30
Revises: d5e2a8b37f14
Create Date: 2026-12-17 17:55:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f4a9c2e71b30"
down_revision: str | Sequence[str] | None = "d5e2a8b37f14"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "scheduled_tasks",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("group_id", sa.BigInteger(), nullable=True),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("trigger_qq_message_id", sa.BigInteger(), nullable=True),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False, server_default=""),
        sa.Column("fire_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("attempts", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
        sa.Column("created_invocation_id", sa.Uuid(), nullable=True),
        sa.Column("fired_invocation_id", sa.Uuid(), nullable=True),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("fired_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancelled_by", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["created_invocation_id"],
            ["invocations.id"],
            name=op.f("fk_scheduled_tasks_created_invocation_id_invocations"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["fired_invocation_id"],
            ["invocations.id"],
            name=op.f("fk_scheduled_tasks_fired_invocation_id_invocations"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_scheduled_tasks")),
    )
    op.create_index(
        "ix_scheduled_tasks_pending_due",
        "scheduled_tasks",
        ["next_attempt_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index(
        "ix_scheduled_tasks_active_scope",
        "scheduled_tasks",
        ["group_id", "user_id"],
        postgresql_where=sa.text("status IN ('pending', 'running')"),
    )
    op.create_index(
        "ix_scheduled_tasks_running_claimed",
        "scheduled_tasks",
        ["claimed_at"],
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index("ix_scheduled_tasks_created", "scheduled_tasks", [sa.text("created_at DESC")])


def downgrade() -> None:
    op.drop_index("ix_scheduled_tasks_created", table_name="scheduled_tasks")
    op.drop_index("ix_scheduled_tasks_running_claimed", table_name="scheduled_tasks")
    op.drop_index("ix_scheduled_tasks_active_scope", table_name="scheduled_tasks")
    op.drop_index("ix_scheduled_tasks_pending_due", table_name="scheduled_tasks")
    op.drop_table("scheduled_tasks")
