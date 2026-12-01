"""Exports of a snapshot as a dataset

A job of its own, like a model export: `dataset_exports` rows are claimed by their lane. `format` is a plugin id
(omnitrain/plugins/dataset_export/), so a new format needs no migration.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None

STATUS = postgresql.ENUM("pending", "assembling", "ready", "failed", name="dataset_export_status", create_type=False)


def upgrade() -> None:
    STATUS.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "dataset_exports",
        sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False),
        sa.Column("id", sa.Uuid(), server_default=sa.text("uuidv7()"), nullable=False),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("format", sa.String(length=64), nullable=False),
        sa.Column("options", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("status", STATUS, server_default="pending", nullable=False),
        sa.Column("bundle_key", sa.Text(), nullable=True),
        sa.Column("byte_size", sa.BigInteger(), nullable=True),
        sa.Column("checksum", sa.CHAR(length=64), nullable=True),
        sa.Column("failed_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("ready_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("attempt", sa.Integer(), server_default="0", nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("claimed_by", sa.Text(), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["version_id"], ["dataset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_dataset_exports_version_id"), "dataset_exports", ["version_id"])
    op.create_index(op.f("ix_dataset_exports_status"), "dataset_exports", ["status"])


def downgrade() -> None:
    op.drop_index(op.f("ix_dataset_exports_status"), table_name="dataset_exports")
    op.drop_index(op.f("ix_dataset_exports_version_id"), table_name="dataset_exports")
    op.drop_table("dataset_exports")
    STATUS.drop(op.get_bind(), checkfirst=True)
