"""An export bundle may be larger than 2 GiB

Bundles are streamed through disk, so their size is bounded by free space rather than by memory, and a language
model's bundle can pass what a 32-bit `byte_size` holds.
"""

import sqlalchemy as sa
from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("exports", "byte_size", existing_type=sa.Integer(), type_=sa.BigInteger())


def downgrade() -> None:
    # Fails if a bundle over 2 GiB exists, which a 32-bit column cannot hold.
    op.alter_column("exports", "byte_size", existing_type=sa.BigInteger(), type_=sa.Integer())
