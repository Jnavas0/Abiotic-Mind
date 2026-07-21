"""add storage quotas and session families

Revision ID: 4f7c9e2a1b6d
Revises: 1e7c05d3fc08
Create Date: 2026-07-21 09:10:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "4f7c9e2a1b6d"
down_revision: Union[str, Sequence[str], None] = "1e7c05d3fc08"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "organizations",
        sa.Column(
            "storage_bytes_limit",
            sa.BigInteger(),
            server_default=sa.text("10737418240"),
            nullable=False,
        ),
    )
    op.add_column("refresh_sessions", sa.Column("family_id", sa.String(length=32), nullable=True))
    op.execute("UPDATE refresh_sessions SET family_id = id WHERE family_id IS NULL")
    with op.batch_alter_table("refresh_sessions") as batch_op:
        batch_op.alter_column("family_id", existing_type=sa.String(length=32), nullable=False)
    op.create_index("ix_refresh_sessions_family_id", "refresh_sessions", ["family_id"], unique=False)
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.alter_column("size_bytes", existing_type=sa.Integer(), type_=sa.BigInteger(), nullable=False)
    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.alter_column(
            "artifact_size_bytes",
            existing_type=sa.Integer(),
            type_=sa.BigInteger(),
            nullable=True,
        )


def downgrade() -> None:
    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.alter_column(
            "artifact_size_bytes",
            existing_type=sa.BigInteger(),
            type_=sa.Integer(),
            nullable=True,
        )
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.alter_column("size_bytes", existing_type=sa.BigInteger(), type_=sa.Integer(), nullable=False)
    op.drop_index("ix_refresh_sessions_family_id", table_name="refresh_sessions")
    with op.batch_alter_table("refresh_sessions") as batch_op:
        batch_op.drop_column("family_id")
    op.drop_column("organizations", "storage_bytes_limit")
