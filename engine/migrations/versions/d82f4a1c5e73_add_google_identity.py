"""add Google identity

Revision ID: d82f4a1c5e73
Revises: c1b74e2d8a90
Create Date: 2026-07-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "d82f4a1c5e73"
down_revision: str | None = "c1b74e2d8a90"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.alter_column(
            "password_hash",
            existing_type=sa.String(length=512),
            nullable=True,
        )
        batch_op.add_column(sa.Column("google_subject", sa.String(length=255), nullable=True))
        batch_op.create_index("ix_users_google_subject", ["google_subject"], unique=True)


def downgrade() -> None:
    connection = op.get_bind()
    connection.execute(
        sa.text(
            "UPDATE users SET password_hash = 'google-only-account-disabled' "
            "WHERE password_hash IS NULL"
        )
    )
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_index("ix_users_google_subject")
        batch_op.drop_column("google_subject")
        batch_op.alter_column(
            "password_hash",
            existing_type=sa.String(length=512),
            nullable=False,
        )
