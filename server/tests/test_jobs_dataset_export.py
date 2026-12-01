"""The dataset export job: a real database, a fake object store, and a throwaway format that copies every file."""

import hashlib
import io
import json
import uuid
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa

from omnitrain.core import constants as C
from omnitrain.core.zipstream import ZipMember
from omnitrain.db.models import (
    Dataset,
    DatasetExport,
    DatasetItem,
    DatasetVersion,
    DatasetVersionItem,
    Project,
    User,
)
from omnitrain.jobs import dataset_export as job
from omnitrain.jobs import queue, reapers
from omnitrain.jobs.recovery import recover_on_startup
from omnitrain.plugins.dataset_export.base import DatasetExportFormat, _registry
from omnitrain.services import cleanup, storage
from omnitrain.settings import get_settings


@pytest.fixture
def copy_format():
    class CopyFormat(DatasetExportFormat):
        id = "test_copy"
        label = "Copy"

        @classmethod
        def build(cls, ctx):
            records = ctx.records()
            column = ctx.column("storage_uri")
            for row, path in zip(records, ctx.files([r[column] for r in records]), strict=False):
                yield ZipMember(f"{row['split']}/{row[C.ITEM_ID_COLUMN_NAME]}{path.suffix}", path, compress=False)
            yield ZipMember("rows.json", json.dumps(records).encode())

    yield CopyFormat
    _registry.unregister("test_copy")


@pytest.fixture
def s3(monkeypatch, tmp_path):
    store: dict[tuple[str, str], bytes] = {}

    def download_file(bucket, key, local_path):
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(store[(bucket, key)])
        return local_path

    monkeypatch.setattr(storage, "download_file", download_file)
    monkeypatch.setattr(storage, "download_bytes", lambda b, k: store[(b, k)])
    monkeypatch.setattr(
        storage, "upload_file", lambda b, k, p, content_type=None: store.__setitem__((b, k), Path(p).read_bytes())
    )
    monkeypatch.setattr(storage, "delete_file", lambda b, k: store.pop((b, k), None))
    monkeypatch.setattr(get_settings(), "temp_dir", tmp_path / "temp")
    return store


async def snapshot_with_files(db, s3, *, fmt="test_copy", options=None, status="assembling", version_status="ready"):
    """A ready image snapshot of two originals and one augmented copy, and an export of it."""
    async with db() as s:
        user = User(name="U", email=f"{uuid.uuid4()}@x.co", password_hash="x")
        s.add(user)
        await s.flush()
        project = Project(user_id=user.id, name="Cats", task="image_classification")
        s.add(project)
        await s.flush()
        s.add(Dataset(project_id=project.id, modality="vision"))
        await s.flush()
        version = DatasetVersion(dataset_id=project.id, version_tag="v1", status=version_status)
        s.add(version)
        await s.flush()
        items = []
        for i, (split, copy) in enumerate([("train", False), ("test", False), ("train", True)]):
            item = DatasetItem(dataset_id=project.id, storage_url=f"pool/{project.id}/{i}.png", byte_size=4)
            if copy:  # an original leaves `augmentation` unset, which stores SQL NULL (an explicit None is JSON null)
                item.augmentation, item.source_item_id = {"copy": 1, "ops": []}, items[0].id
            s.add(item)
            await s.flush()
            s.add(DatasetVersionItem(version_id=version.id, item_id=item.id, split_type=split))
            items.append(item)
        export = DatasetExport(
            version_id=version.id, user_id=user.id, format=fmt, options=options or {}, status=status, attempt=1
        )
        s.add(export)
        await s.commit()

    frame = pd.DataFrame(
        {
            "image_path": [f"s3://{C.BUCKET_DATASETS}/{item.storage_url}" for item in items],
            "class": ["cat", "dog", "cat"],
            "split": ["train", "test", "train"],
            C.ITEM_ID_COLUMN_NAME: [str(item.id) for item in items],
        }
    )
    buf = io.BytesIO()
    frame.to_parquet(buf)
    s3[(C.BUCKET_DATASETS, storage.snapshot_parquet_key(str(version.id)))] = buf.getvalue()
    manifest = {
        "columns": [
            {"name": "image_path", "kind": "storage_uri"},
            {"name": "class", "kind": "label"},
            {"name": "split", "kind": "split"},
            {"name": C.ITEM_ID_COLUMN_NAME, "kind": "item_id"},
        ],
        "classes": ["cat", "dog"],
    }
    s3[(C.BUCKET_DATASETS, storage.snapshot_manifest_key(str(version.id)))] = json.dumps(manifest).encode()
    for i, item in enumerate(items):
        s3[(C.BUCKET_DATASETS, item.storage_url)] = f"png{i}".encode()
    return export.id, version.id, items


async def row(db, export_id) -> DatasetExport:
    async with db() as s:
        return (await s.execute(sa.select(DatasetExport).where(DatasetExport.id == export_id))).scalar_one()


async def test_it_zips_the_snapshot_and_marks_the_export_ready(db, s3, copy_format):
    export_id, version_id, items = await snapshot_with_files(db, s3)
    await job.run_dataset_export(export_id)

    e = await row(db, export_id)
    assert e.status == "ready", e.failed_message
    assert e.bundle_key == f"snapshots/{version_id}/exports/{export_id}.zip"
    zipped = s3[(C.BUCKET_DATASETS, e.bundle_key)]
    assert e.byte_size == len(zipped) and e.checksum == hashlib.sha256(zipped).hexdigest() and e.ready_at
    with zipfile.ZipFile(io.BytesIO(zipped)) as zf:
        names = set(zf.namelist())
        # The augmented copy (the third item) is left out unless asked for.
        assert names == {f"train/{items[0].id}.png", f"test/{items[1].id}.png", "rows.json"}
        assert zf.read(f"test/{items[1].id}.png") == b"png1"
    assert not any((get_settings().temp_dir / job.TEMP_SUBDIR).iterdir())


async def test_augmented_copies_are_included_when_asked(db, s3, copy_format):
    export_id, _, items = await snapshot_with_files(db, s3, options={"includeAugmented": True})
    await job.run_dataset_export(export_id)
    e = await row(db, export_id)
    with zipfile.ZipFile(io.BytesIO(s3[(C.BUCKET_DATASETS, e.bundle_key)])) as zf:
        assert f"train/{items[2].id}.png" in zf.namelist()


@pytest.mark.parametrize(("version_status", "free"), [("building", None), ("ready", 1)])
async def test_a_failure_the_user_must_act_on_fails_at_once(db, s3, copy_format, monkeypatch, version_status, free):
    if free is not None:
        monkeypatch.setattr(storage, "free_bytes", lambda path: free)
    export_id, _, _ = await snapshot_with_files(db, s3, version_status=version_status)
    await job.run_dataset_export(export_id)
    e = await row(db, export_id)
    assert e.status == "failed" and ("not ready" in e.failed_message or "disk space" in e.failed_message)


async def test_other_errors_are_left_to_the_lane_which_retries_them(db, s3, copy_format):
    export_id, _, items = await snapshot_with_files(db, s3)
    del s3[(C.BUCKET_DATASETS, items[1].storage_url)]
    with pytest.raises(KeyError):
        await job.run_dataset_export(export_id)
    await job.handle_failure(export_id, KeyError("gone"))
    e = await row(db, export_id)
    assert e.status == "pending" and "gone" in e.last_error


async def test_an_export_that_failed_meanwhile_drops_its_upload(db, s3, copy_format, monkeypatch):
    export_id, version_id, _ = await snapshot_with_files(db, s3)
    upload = storage.upload_file

    def upload_then_lose_the_row(bucket, key, path, content_type=None):
        upload(bucket, key, path, content_type)
        import asyncio

        async def fail():
            async with db() as s:
                await s.execute(sa.delete(DatasetExport).where(DatasetExport.id == export_id))
                await s.commit()

        asyncio.run_coroutine_threadsafe(fail(), loop).result(timeout=10)

    import asyncio

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(storage, "upload_file", upload_then_lose_the_row)
    await job.run_dataset_export(export_id)
    assert (C.BUCKET_DATASETS, storage.dataset_export_key(str(version_id), str(export_id))) not in s3


async def test_the_lane_claims_pending_exports(db, s3, copy_format):
    export_id, _, _ = await snapshot_with_files(db, s3, status="pending")
    assert await queue.claim_one(queue.DATASET_EXPORT, "me", 60) == export_id
    assert (await row(db, export_id)).status == "assembling"


@pytest.mark.parametrize(("attempt", "expected"), [(1, "pending"), (3, "failed")])
async def test_restart_and_expired_leases_requeue_or_fail_it(db, s3, copy_format, app, attempt, expected):
    export_id, _, _ = await snapshot_with_files(db, s3)
    async with db() as s:
        await s.execute(sa.update(DatasetExport).where(DatasetExport.id == export_id).values(attempt=attempt))
        await s.commit()
    report = await recover_on_startup()
    assert (await row(db, export_id)).status == expected
    assert report.dataset_exports_requeued + report.dataset_exports_failed == 1

    async with db() as s:
        await s.execute(
            sa.update(DatasetExport)
            .where(DatasetExport.id == export_id)
            .values(status="assembling", lease_expires_at=sa.func.now() - sa.text("interval '1 minute'"))
        )
        await s.commit()
    assert await reapers.expired_leases() == 1
    assert (await row(db, export_id)).status == expected


def test_files_come_in_the_order_asked_and_are_deleted_once_passed(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def download(bucket, key, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_text(key)

    uris = [f"s3://b/k{i}.txt" for i in range(job.FETCH_AHEAD * 2 + 3)]
    with ThreadPoolExecutor(4) as pool:
        files = job.SnapshotFiles(tmp_path, pool, download)
        seen = []
        previous = None
        for path in files(uris):
            if previous is not None:
                assert not previous.exists()
            seen.append(path.read_text())
            previous = path
    assert seen == [f"k{i}.txt" for i in range(len(uris))]


def test_deleting_a_snapshot_also_deletes_its_dataset_exports():
    steps = cleanup._version_steps("v-id", "v1")
    assert (storage.delete_prefix, (C.BUCKET_DATASETS, "snapshots/v-id/exports/")) in steps
