"""add provider allocation timestamp

Revision ID: c1b74e2d8a90
Revises: 9a31d6e7c2f4
Create Date: 2026-07-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "c1b74e2d8a90"
down_revision: str | None = "9a31d6e7c2f4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "training_jobs",
        sa.Column("provider_allocated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("training_jobs", "provider_allocated_at")
