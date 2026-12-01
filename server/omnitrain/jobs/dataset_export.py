"""Build a dataset export: a ready snapshot's rows and files, laid out by a format plugin, zipped and uploaded.

The lane claims a `pending` row into `assembling`; this job walks it to `ready`. Files are downloaded a few at a time
into a working folder, zipped to disk and dropped, so memory does not grow with the dataset. A `ValueError` (not
enough disk, nothing to export) fails the export at once with its message; anything else is retried by
`handle_failure` until the attempts run out.
"""

import itertools
import logging
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import sqlalchemy as sa

from omnitrain.core import constants as C
from omnitrain.core.executors import export_executor, run_in_executor
from omnitrain.core.zipstream import sha256_file, write_zip
from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import DatasetExport, DatasetItem, DatasetVersion, DatasetVersionItem, Project
from omnitrain.domain.dataset_export import file_extension, split_s3_uri
from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.jobs import queue
from omnitrain.plugins.dataset_export.base import DatasetExportContext, DatasetExportFormat
from omnitrain.plugins.dataset_export.registry import get_dataset_export_format
from omnitrain.services import storage
from omnitrain.services.snapshot import read_snapshot_manifest

logger = logging.getLogger(__name__)

TEMP_SUBDIR = "dataset-exports"
FETCH_THREADS = 8
# Downloads kept in flight ahead of the zip writer, which bounds the disk used by files not zipped yet.
FETCH_AHEAD = 16
# The downloaded files plus the zip made from them.
DISK_PER_ITEM_BYTE = 2.1


class SnapshotFiles:
    """Downloads a snapshot's files in the order a format asks for them, a few ahead, and deletes each one once the
    next is asked for (by then it is in the zip)."""

    def __init__(self, workdir: Path, pool: ThreadPoolExecutor, download: Callable[[str, str, str], Any]) -> None:
        self._workdir = workdir
        self._pool = pool
        self._download = download
        self._names = itertools.count()

    def _fetch(self, uri: str, path: Path) -> Path:
        bucket, key = split_s3_uri(uri)
        self._download(bucket, key, str(path))
        return path

    def __call__(self, uris: Sequence[str]) -> Iterator[Path]:
        remaining = iter(uris)
        pending: deque[Future[Path]] = deque()

        def submit() -> None:
            uri = next(remaining, None)
            if uri is not None:
                path = self._workdir / "files" / f"{next(self._names)}{file_extension(uri)}"
                pending.append(self._pool.submit(self._fetch, uri, path))

        for _ in range(FETCH_AHEAD):
            submit()
        previous: Path | None = None
        while pending:
            future = pending.popleft()
            submit()
            path = future.result()
            if previous is not None:
                previous.unlink(missing_ok=True)
            yield path
            previous = path


@dataclass
class _Job:
    version_id: uuid.UUID
    version_tag: str
    project_name: str
    task: str
    format: str
    augmented_ids: set[str]
    item_bytes: int


async def _load(export_id: uuid.UUID) -> _Job | None:
    async with get_sessionmaker()() as session:
        row = await session.get(DatasetExport, export_id)
        if row is None or row.status != "assembling":
            return None  # deleted, or recovered by another path: nothing to do
        version = await session.get(DatasetVersion, row.version_id)
        project = await session.get(Project, version.dataset_id) if version else None
        if version is None or project is None or version.status != "ready":
            raise ValueError("The snapshot is not ready")
        members = (
            sa.select(DatasetItem.id, DatasetItem.byte_size, DatasetItem.augmentation.is_not(None))
            .join(DatasetVersionItem, DatasetVersionItem.item_id == DatasetItem.id)
            .where(DatasetVersionItem.version_id == version.id)
        )
        rows = (await session.execute(members)).all()
        include = bool((row.options or {}).get("includeAugmented"))
        augmented = set() if include else {str(item_id) for item_id, _, is_copy in rows if is_copy}
        item_bytes = sum(size or 0 for item_id, size, _ in rows if str(item_id) not in augmented)
        return _Job(
            version_id=version.id,
            version_tag=version.version_tag,
            project_name=project.name,
            task=project.task,
            format=row.format,
            augmented_ids=augmented,
            item_bytes=item_bytes,
        )


def _write(
    fmt: type[DatasetExportFormat], context: Callable[[SnapshotFiles], DatasetExportContext], workdir: Path
) -> Path:
    zip_path = workdir / "export.zip"
    with ThreadPoolExecutor(FETCH_THREADS, thread_name_prefix="dataset-fetch") as pool:
        files = SnapshotFiles(workdir, pool, storage.download_file)
        try:
            write_zip(fmt.build(context(files)), zip_path)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return zip_path


async def _assemble(job: _Job, workdir: Path) -> Path:
    needed = int(job.item_bytes * DISK_PER_ITEM_BYTE)
    workdir.mkdir(parents=True, exist_ok=True)
    free = storage.free_bytes(workdir)
    if needed > free:
        raise ValueError(
            f"Not enough disk space to export this snapshot: it needs about {needed / 1024**3:.1f} GiB and "
            f"{free / 1024**3:.1f} GiB are free."
        )
    parquet = str(workdir / C.DATASET_VERSION_FILENAME)
    await run_in_executor(
        None, storage.download_file, C.BUCKET_DATASETS, storage.snapshot_parquet_key(str(job.version_id)), parquet
    )
    frame = await run_in_executor(None, pd.read_parquet, parquet)
    if job.augmented_ids:
        frame = frame[~frame[C.ITEM_ID_COLUMN_NAME].isin(job.augmented_ids)]
    if frame.empty:
        raise ValueError("The snapshot has no rows to export")
    snapshot = await read_snapshot_manifest(job.version_id)
    task = get_task_descriptor(job.task)

    def context(files: SnapshotFiles) -> DatasetExportContext:
        return DatasetExportContext(
            task=task,
            frame=frame,
            columns=snapshot.columns,
            classes=list(snapshot.label_class_names),
            project_name=job.project_name,
            version_tag=job.version_tag,
            files=files,
        )

    return await run_in_executor(export_executor, _write, get_dataset_export_format(job.format), context, workdir)


async def _finish(export_id: uuid.UUID, values: dict[str, Any]) -> bool:
    """The guarded final transition; False if something else already moved the row on."""
    async with get_sessionmaker()() as session:
        result = await session.execute(
            sa.update(DatasetExport)
            .where(DatasetExport.id == export_id, DatasetExport.status == "assembling")
            .values(**values, claimed_by=None, lease_expires_at=None)
        )
        await session.commit()
    return result.rowcount > 0


async def _drop_if_unused(export_id: uuid.UUID, key: str) -> None:
    """As for a model export bundle: another attempt writes the same key, so only an export that is gone or has failed
    for good leaves its upload behind."""
    async with get_sessionmaker()() as session:
        row = await session.get(DatasetExport, export_id)
    if row is None or row.status == "failed":
        await run_in_executor(None, storage.delete_file, C.BUCKET_DATASETS, key)


async def run_dataset_export(export_id: uuid.UUID) -> None:
    workdir = storage.temp_dir_for(TEMP_SUBDIR, str(export_id))
    try:
        job = await _load(export_id)
        if job is None:
            return
        zip_path = await _assemble(job, workdir)
        byte_size = zip_path.stat().st_size
        checksum = await run_in_executor(export_executor, sha256_file, zip_path)
        key = storage.dataset_export_key(str(job.version_id), str(export_id))
        await run_in_executor(None, storage.upload_file, C.BUCKET_DATASETS, key, str(zip_path), "application/zip")
        ready = {
            "status": "ready", "bundle_key": key, "byte_size": byte_size, "checksum": checksum,
            "ready_at": sa.func.now(),
        }  # fmt: skip
        if not await _finish(export_id, ready):
            await _drop_if_unused(export_id, key)
    except ValueError as e:
        logger.warning("Dataset export %s failed: %s", export_id, e)
        await _finish(export_id, {"status": "failed", "failed_message": str(e)[:500]})
    finally:
        await run_in_executor(None, storage.cleanup_temp, TEMP_SUBDIR, str(export_id))


async def handle_failure(job_id: uuid.UUID, exc: BaseException) -> None:
    """An attempt failed: retry after a delay, or fail for good once attempts are exhausted."""
    error = f"{type(exc).__name__}: {exc}"
    logger.error("Dataset export %s failed: %s", job_id, error)
    await queue.release_or_fail(queue.DATASET_EXPORT, job_id, error, final_values={"failed_message": error[:500]})
