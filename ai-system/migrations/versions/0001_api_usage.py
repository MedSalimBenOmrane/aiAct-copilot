"""api_usage : une ligne par question (réservation, coût réel, statut), T-21.

Revision ID: 0001_api_usage
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001_api_usage"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "api_usage",
        sa.Column("request_id", sa.Text, primary_key=True),
        sa.Column("user_hash", sa.Text, nullable=False),  # empreinte salée, jamais user_ref
        sa.Column("day", sa.Date, nullable=False),  # jour UTC
        sa.Column("reserved_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("spent_usd", sa.Numeric(12, 6)),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("settled_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('reserved', 'done', 'cancelled', 'failed', 'expired')", name="status_ok"
        ),
    )
    op.create_index("api_usage_day", "api_usage", ["day"])
    op.create_index("api_usage_user_day", "api_usage", ["user_hash", "day"])
    op.create_index(
        "api_usage_open", "api_usage", ["status"], postgresql_where=sa.text("status = 'reserved'")
    )


def downgrade() -> None:
    op.drop_table("api_usage")
