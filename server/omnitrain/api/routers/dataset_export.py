"""Snapshot exports as a downloadable dataset, in a pluggable format.

GET /dataset-export-formats lists the installed formats (omnitrain/plugins/dataset_export/formats/, one class each).
POST /versions/{id}/exports inserts a `pending` row and returns 202. One job (jobs/dataset_export.py) walks it
pending -> assembling -> ready | failed.
"""

import uuid
from typing import Annotated

import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import RedirectResponse

from omnitrain.api.deps import DatasetExportDep, SessionDep, UserId, VersionDep, owned_version
from omnitrain.core import constants as C
from omnitrain.db.models import DatasetExport, Project
from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.jobs.dispatcher import nudge
from omnitrain.plugins.dataset_export.registry import find_dataset_export_format, list_dataset_export_formats
from omnitrain.schemas.datasets import (
    CreateDatasetExportBody,
    DatasetExportAccepted,
    DatasetExportFormatListResponse,
    DatasetExportFormatOut,
    DatasetExportListResponse,
    DatasetExportResponse,
    DatasetExportRow,
)
from omnitrain.services import plugin_settings, storage

router = APIRouter(tags=["dataset-export"])


@router.get("/dataset-export-formats", response_model=DatasetExportFormatListResponse)
async def list_dataset_formats(
    user_id: UserId, session: SessionDep, version_id: Annotated[uuid.UUID | None, Query(alias="versionId")] = None
) -> DatasetExportFormatListResponse:
    """Installed formats in display order; with `versionId`, only those that suit that snapshot's task."""
    task = None
    if version_id is not None:
        version = await owned_version(version_id, user_id, session)
        project = await session.get(Project, version.dataset_id)
        task = get_task_descriptor(project.task)
    return DatasetExportFormatListResponse(
        formats=[
            DatasetExportFormatOut(id=f.id, label=f.label, description=f.description)
            for f in list_dataset_export_formats(task)
        ]
    )


@router.post("/versions/{version_id}/exports", status_code=202, response_model=DatasetExportAccepted)
async def create_dataset_export(
    body: CreateDatasetExportBody, version: VersionDep, session: SessionDep
) -> DatasetExportAccepted:
    if version.version_tag is None or version.status != "ready":
        raise HTTPException(409, "Only a ready snapshot can be exported")
    export_format = find_dataset_export_format(body.format)
    if export_format is None:
        raise HTTPException(400, f"Unknown export format '{body.format}'")
    project = await session.get(Project, version.dataset_id)
    if not export_format.supports(get_task_descriptor(project.task)):
        raise HTTPException(400, f"Export format '{body.format}' does not support this project's task")
    if not plugin_settings.is_enabled("dataset_export_format", export_format.id, project.task):
        raise HTTPException(400, f"Export format '{body.format}' has been disabled by an administrator")

    row = DatasetExport(
        version_id=version.id,
        user_id=project.user_id,
        format=body.format,
        options={"includeAugmented": body.include_augmented},
        status="pending",
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    nudge("dataset_export")
    return DatasetExportAccepted(export_id=row.id)


@router.get("/versions/{version_id}/exports", response_model=DatasetExportListResponse)
async def list_version_exports(version: VersionDep, session: SessionDep) -> DatasetExportListResponse:
    rows = (
        (
            await session.execute(
                sa.select(DatasetExport)
                .where(DatasetExport.version_id == version.id)
                .order_by(DatasetExport.created_at.desc(), DatasetExport.id.desc())
            )
        )
        .scalars()
        .all()
    )
    return DatasetExportListResponse(exports=[DatasetExportRow.model_validate(r) for r in rows])


@router.get("/dataset-exports/{export_id}", response_model=DatasetExportResponse)
async def get_dataset_export(export: DatasetExportDep) -> DatasetExportResponse:
    return DatasetExportResponse(export=DatasetExportRow.model_validate(export))


@router.get("/dataset-exports/{export_id}/download", include_in_schema=False)
async def download_dataset_export(export: DatasetExportDep) -> RedirectResponse:
    """302 to a presigned URL for the zip."""
    if export.status != "ready" or not export.bundle_key:
        raise HTTPException(404, "Export is not ready for download")
    return RedirectResponse(storage.get_download_url(C.BUCKET_DATASETS, export.bundle_key), status_code=302)
