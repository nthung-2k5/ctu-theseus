"""Assemble an export bundle zip and upload it.

assemble_files() is pure (a model and a manifest in, a file list out) and delegates the layout to the export format
class (omnitrain/plugins/export/formats/), so each format's layout can be tested on its own. build_bundle() is
the thin async wrapper that loads the inputs, zips in the export executor, uploads, and owns the
final `ready` / `failed` transition. It never raises. The model is downloaded to disk and streamed into a zip on
disk, so a bundle's size is bounded by free disk space rather than by memory.
"""

import asyncio
import io
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from omnitrain.core import constants as C
from omnitrain.core.executors import export_executor, run_in_executor
from omnitrain.core.zipstream import ZIP_EPOCH, sha256_file, write_zip
from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import ModelExport, Project, TrainingRun
from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.plugins.backends.base import ARTIFACT_FILENAMES
from omnitrain.plugins.export.common import (
    TEMPLATES,
    BundleFile,
    GoldenSample,
    dart_package_name,
    dumps,
    render,
    template,
)
from omnitrain.plugins.export.formats.base import BundleContext
from omnitrain.plugins.export.metadata import extract_preprocessing
from omnitrain.plugins.export.registry import get_export_format
from omnitrain.services import storage

logger = logging.getLogger(__name__)

__all__ = ["TEMPLATES", "ZIP_EPOCH", "BundleFile", "GoldenSample", "dart_package_name", "dumps", "render", "template"]

# Subdirectory of the temp dir that holds one folder per export being assembled.
TEMP_SUBDIR = "bundles"
# The artifact on disk plus the bundle built from it, which for stored (uncompressed) weights is as large again.
DISK_PER_ARTIFACT_BYTE = 2.1


def resolve_sample_file(input_value: Any, download) -> tuple[str, bytes] | None:
    """Turn expected.json's raw inputValue into an actual file to embed under sample/.

    An s3:// URI (file-backed modalities) is downloaded; a string becomes input.txt; anything else
    becomes input.json. download(bucket, key) may raise, which yields None (no sample, so no verify).
    """
    if isinstance(input_value, str) and input_value.startswith("s3://"):
        rest = input_value[len("s3://") :]
        if "/" not in rest:
            return None
        bucket, key = rest.split("/", 1)
        ext = key[key.rfind(".") :] if "." in key else ""
        try:
            return f"input{ext}", download(bucket, key)
        except Exception:
            return None
    if isinstance(input_value, str):
        return "input.txt", input_value.encode()
    if input_value is not None:
        return "input.json", dumps(input_value).encode()
    return None


def to_bundle_local(expected: dict[str, Any], sample_filename: str) -> bytes:
    """expected.json rewritten to reference the sample by its bundle-local path."""
    local = {
        "schemaVersion": 1,
        "sampleFile": f"sample/{sample_filename}",
        "outputColumn": expected.get("outputColumn"),
        "outputType": expected.get("outputType"),
        "predictions": expected.get("predictions"),
    }
    if expected.get("detections") is not None:
        # A detector's boxes, besides `predictions` (its best confidence per class): what its verify script compares.
        local["detections"] = expected["detections"]
    if expected.get("tags") is not None:
        # A tagger's tag for each word of the sample, besides an empty `predictions`: what its verify script compares.
        local["tags"] = expected["tags"]
    if expected.get("text") is not None:
        # A language model's answer to the sample, besides an empty `predictions`: what its verify script compares.
        local["text"] = expected["text"]
    return dumps(local).encode()


def assemble_files(
    *,
    run_name: str,
    task_label: str,
    format_id: str,
    model: bytes | Path,
    preprocessing: dict[str, Any],
    golden: GoldenSample | None,
) -> list[BundleFile]:
    fmt = get_export_format(format_id)
    ctx = BundleContext(
        run_name=run_name,
        task_label=task_label,
        format_label=fmt.label,
        artifact_filename=ARTIFACT_FILENAMES[fmt.artifact],
        model=model,
        preprocessing=preprocessing,
        golden=golden if fmt.needs_golden else None,
    )
    fmt.assemble(ctx)
    return ctx.files


def make_zip(files: list[BundleFile]) -> bytes:
    """The bundle in memory, for small bundles and tests. build_bundle writes to disk instead."""
    buf = io.BytesIO()
    write_zip(files, buf)
    return buf.getvalue()


# -- Orchestration ---------------------------------------------------------------------------


async def _load_golden(run_id: uuid.UUID, replay: dict[str, Any] | None) -> GoldenSample | None:
    """The worker-written expected.json (if any) and its resolved sample file, with bundle-local paths.

    `replay` is the bundle's `datasetPreprocessing`. A golden sample made from an already preprocessed input would
    have the client preprocess it a second time, so one not marked as raw for this recipe is left out."""
    loop = asyncio.get_running_loop()
    key = storage.expected_sample_key(str(run_id))
    if not await loop.run_in_executor(None, storage.file_exists, C.BUCKET_MODELS, key):
        return None
    expected = json.loads(await loop.run_in_executor(None, storage.download_bytes, C.BUCKET_MODELS, key))
    if replay and expected.get("datasetPreprocessing") != replay["recipe"]:
        return None
    sample = await loop.run_in_executor(None, resolve_sample_file, expected.get("inputValue"), storage.download_bytes)
    if sample is None:
        return None
    filename, data = sample
    return GoldenSample(to_bundle_local(expected, filename), filename, data)


def _download_artifact(key: str, workdir: Path) -> Path:
    """The converted model on disk, refused up front when there is no room for it and the bundle built from it."""
    needed = int(storage.object_size(C.BUCKET_MODELS, key) * DISK_PER_ARTIFACT_BYTE)
    free = storage.free_bytes(workdir)
    if needed > free:
        raise ValueError(
            f"Not enough disk space to build this export: it needs about {needed / 1024**3:.1f} GiB and "
            f"{free / 1024**3:.1f} GiB are free."
        )
    return Path(storage.download_file(C.BUCKET_MODELS, key, str(workdir / key.rsplit("/", 1)[-1])))


async def _assemble(export_id: uuid.UUID, workdir: Path) -> tuple[uuid.UUID, list[BundleFile]]:
    async with get_sessionmaker()() as session:
        row = await session.get(ModelExport, export_id)
        if row is None:
            raise ValueError(f"Export {export_id} not found")
        run = await session.get(TrainingRun, row.run_id)
        project = await session.get(Project, run.project_id) if run else None
        if run is None or project is None:
            raise ValueError(f"Run {row.run_id} or its project not found")
        preprocessing = await extract_preprocessing(session, run.id)
        format_id = row.format
        run_id, run_name = run.id, run.name
        task_label = get_task_descriptor(project.task).label

    fmt = get_export_format(format_id)
    workdir.mkdir(parents=True, exist_ok=True)
    artifact_key = storage.export_key(str(run_id), ARTIFACT_FILENAMES[fmt.artifact])
    model = await run_in_executor(None, _download_artifact, artifact_key, workdir)
    golden = await _load_golden(run_id, preprocessing.get("datasetPreprocessing")) if fmt.needs_golden else None
    files = assemble_files(
        run_name=run_name, task_label=task_label, format_id=format_id,
        model=model, preprocessing=preprocessing, golden=golden,
    )  # fmt: skip
    return run_id, files


async def _drop_if_unused(export_id: uuid.UUID, key: str) -> None:
    """Delete an uploaded bundle that no row will ever point at. Another attempt of the same export writes the same
    key, so it is only deleted when the export is gone or has failed for good."""
    async with get_sessionmaker()() as session:
        row = await session.get(ModelExport, export_id)
    if row is None or row.status == "failed":
        await run_in_executor(None, storage.delete_file, C.BUCKET_MODELS, key)


async def build_bundle(export_id: uuid.UUID) -> None:
    """Build one export zip, upload it, and flip assembling -> ready | failed. Never raises.

    Both transitions are guarded on status = 'assembling': if startup recovery or a lease reaper
    already moved the row on, this result is stale and must not overwrite it.
    """
    uploaded: str | None = None
    workdir = storage.temp_dir_for(TEMP_SUBDIR, str(export_id))
    try:
        run_id, files = await _assemble(export_id, workdir)
        zip_path = workdir / "bundle.zip"
        await run_in_executor(export_executor, write_zip, files, zip_path)
        byte_size = zip_path.stat().st_size
        checksum = await run_in_executor(export_executor, sha256_file, zip_path)
        key = storage.bundle_key(str(run_id), str(export_id))
        await run_in_executor(None, storage.upload_file, C.BUCKET_MODELS, key, str(zip_path), "application/zip")
        uploaded = key
        values: dict[str, Any] = {
            "status": "ready", "bundle_key": key, "byte_size": byte_size, "checksum": checksum,
            "ready_at": sa.func.now(), "claimed_by": None, "lease_expires_at": None,
        }  # fmt: skip
    except Exception as e:
        logger.exception("Export assembly failed for %s", export_id)
        values = {
            "status": "failed", "failed_message": str(e)[:500], "claimed_by": None, "lease_expires_at": None,
        }  # fmt: skip
    finally:
        await run_in_executor(None, storage.cleanup_temp, TEMP_SUBDIR, str(export_id))
    try:
        async with get_sessionmaker()() as session:
            result = await session.execute(
                sa.update(ModelExport)
                .where(ModelExport.id == export_id, ModelExport.status == "assembling")
                .values(**values)
            )
            await session.commit()
        if uploaded is not None and result.rowcount == 0:
            await _drop_if_unused(export_id, uploaded)
    except Exception:
        logger.exception("Could not record the assembly outcome for export %s", export_id)
