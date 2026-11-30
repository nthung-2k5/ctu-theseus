"""A snapshot keeps what serving needs to repeat its preprocessing

The statistics a preprocessing op fits on the train split (a column's mean and standard deviation, its minimum and
maximum) were used to build the snapshot and then thrown away, so nothing could apply them to a new input.
`preprocessing_replay` stores the train split's ops with that state. It is a column of its own, never part of the
config a client sends. Rows built before this are NULL and are refitted from the same train items when first needed.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("dataset_versions", sa.Column("preprocessing_replay", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("dataset_versions", "preprocessing_replay")
