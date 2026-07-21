"""add usage ledger and runtime limits

Revision ID: 9a31d6e7c2f4
Revises: 4f7c9e2a1b6d
Create Date: 2026-07-21 10:20:00
"""

from typing import Sequence, Union
import uuid

import sqlalchemy as sa
from alembic import op


revision: str = "9a31d6e7c2f4"
down_revision: Union[str, Sequence[str], None] = "4f7c9e2a1b6d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "training_jobs",
        sa.Column(
            "max_runtime_seconds",
            sa.Integer(),
            server_default=sa.text("14400"),
            nullable=False,
        ),
    )
    op.create_table(
        "usage_records",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("organization_id", sa.String(length=32), nullable=False),
        sa.Column("job_id", sa.String(length=32), nullable=True),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("provider_resource_id", sa.String(length=128), nullable=True),
        sa.Column("quantity_seconds", sa.Integer(), nullable=False),
        sa.Column("cost_per_hour", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("reference", sa.String(length=160), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["training_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("reference", name="uq_usage_record_reference"),
    )
    op.create_index("ix_usage_records_job_id", "usage_records", ["job_id"], unique=False)
    op.create_index("ix_usage_records_occurred_at", "usage_records", ["occurred_at"], unique=False)
    op.create_index("ix_usage_records_organization_id", "usage_records", ["organization_id"], unique=False)
    op.create_index("ix_usage_org_occurred", "usage_records", ["organization_id", "occurred_at"], unique=False)

    connection = op.get_bind()
    existing = connection.execute(
        sa.text(
            """
            SELECT id, organization_id, provider, provider_resource_id,
                   billed_gpu_seconds, provider_cost_per_hour,
                   COALESCE(finished_at, updated_at, created_at) AS occurred_at
            FROM training_jobs
            WHERE runner_kind = 'cloud' AND billed_gpu_seconds > 0
            """
        )
    ).mappings()
    usage = sa.table(
        "usage_records",
        sa.column("id", sa.String()),
        sa.column("organization_id", sa.String()),
        sa.column("job_id", sa.String()),
        sa.column("provider", sa.String()),
        sa.column("provider_resource_id", sa.String()),
        sa.column("quantity_seconds", sa.Integer()),
        sa.column("cost_per_hour", sa.Float()),
        sa.column("source", sa.String()),
        sa.column("reference", sa.String()),
        sa.column("occurred_at", sa.DateTime(timezone=True)),
    )
    for row in existing:
        connection.execute(
            usage.insert().values(
                id=uuid.uuid4().hex,
                organization_id=row["organization_id"],
                job_id=row["id"],
                provider=row["provider"] or "runpod",
                provider_resource_id=row["provider_resource_id"],
                quantity_seconds=row["billed_gpu_seconds"],
                cost_per_hour=row["provider_cost_per_hour"],
                source="migration",
                reference=f"{row['id']}:migration",
                occurred_at=row["occurred_at"],
            )
        )


def downgrade() -> None:
    op.drop_index("ix_usage_org_occurred", table_name="usage_records")
    op.drop_index("ix_usage_records_organization_id", table_name="usage_records")
    op.drop_index("ix_usage_records_occurred_at", table_name="usage_records")
    op.drop_index("ix_usage_records_job_id", table_name="usage_records")
    op.drop_table("usage_records")
    op.drop_column("training_jobs", "max_runtime_seconds")
