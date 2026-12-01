import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from omnitrain.db import enums as e
from omnitrain.db.base import Base
from omnitrain.db.models._common import created_at, pg_enum, updated_at, uuid_pk
from omnitrain.db.models.training import JobColumns

dataset_export_status_t = pg_enum(e.DatasetExportStatus, "dataset_export_status")


class DatasetExport(JobColumns, Base):
    """One export of a snapshot as a downloadable dataset (omnitrain/plugins/dataset_export/).

    Status flow: pending (queued) -> assembling -> ready | failed.
    """

    __tablename__ = "dataset_exports"

    max_attempts: Mapped[int] = mapped_column(sa.Integer, server_default="3")

    id: Mapped[uuid.UUID] = uuid_pk()
    version_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"))
    # A dataset export format plugin id: free text, like `exports.format`.
    format: Mapped[str] = mapped_column(sa.String(64))
    # {"includeAugmented": bool}
    options: Mapped[Any] = mapped_column(JSONB, server_default=sa.text("'{}'::jsonb"))
    status: Mapped[str] = mapped_column(dataset_export_status_t, server_default="pending", index=True)
    bundle_key: Mapped[str | None] = mapped_column(sa.Text)
    byte_size: Mapped[int | None] = mapped_column(sa.BigInteger)
    checksum: Mapped[str | None] = mapped_column(sa.CHAR(64))
    failed_message: Mapped[str | None] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = created_at()
    ready_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    updated_at: Mapped[datetime] = updated_at()
