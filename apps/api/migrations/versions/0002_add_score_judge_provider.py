"""Add judge_provider column to scores table for full provider provenance.

Revision ID: 0002_add_score_judge_provider
Revises: 0001_initial_schema
Create Date: 2026-11-29 20:16:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_add_score_judge_provider"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "scores",
        sa.Column(
            "judge_provider",
            sa.String(length=64),
            nullable=False,
            server_default="unknown",
        ),
    )


def downgrade() -> None:
    op.drop_column("scores", "judge_provider")
