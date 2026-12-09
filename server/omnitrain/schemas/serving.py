"""Request/response models for inference and export."""

import uuid
from datetime import datetime
from typing import Any, Literal

from omnitrain.db.enums import ExportStatus
from omnitrain.schemas.common import ApiModel


class PredictResponse(ApiModel):
    """One prediction. `output` is one of the framework-neutral shapes in domain/predict.py, told
    apart by `kind`: classification | regression | text | tokens | detections | cluster | anomaly."""

    output: Any
    # The snapshot's preprocessing ops that the server applied to the input before the model saw it, in order.
    preprocessing: list[str] = []


class CreateExportBody(ApiModel):
    # An id from GET /api/export-formats.
    format: str


class ExportAccepted(ApiModel):
    export_id: uuid.UUID


class ExportRow(ApiModel):
    id: uuid.UUID
    run_id: uuid.UUID
    user_id: uuid.UUID
    format: str
    status: ExportStatus
    bundle_key: str | None
    byte_size: int | None
    checksum: str | None
    failed_message: str | None
    created_at: datetime
    ready_at: datetime | None
    updated_at: datetime


class ExportFormatOut(ApiModel):
    id: str
    label: str
    description: str
    notice: str
    group: str
    # Which converted model this format is built from (e.g. onnx, hf_model).
    artifact: str


class ExportFormatListResponse(ApiModel):
    formats: list[ExportFormatOut]


class ExportListResponse(ApiModel):
    exports: list[ExportRow]


class ExportResponse(ApiModel):
    # `export` is not a reserved word in Python, but keep the wire name explicit and stable.
    export: ExportRow


class PublishedAppOut(ApiModel):
    # The public link: whoever has it can open the app (and so download the model).
    url: str
    # building until the app's PWA export is ready; failed if that build failed (publishing again retries it).
    status: Literal["building", "ready", "failed"]
    failed_message: str | None
    export_id: uuid.UUID
    created_at: datetime


class RunAppResponse(ApiModel):
    # The run's hosted app, or null when it is not published.
    app: PublishedAppOut | None
    # Why this run cannot be shared as an app (a server without hosted apps, a kind of model the app does not run);
    # null when it can.
    unavailable_reason: str | None
