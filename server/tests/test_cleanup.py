import uuid

import pytest

from omnitrain.db.models import Dataset, DatasetItem, DatasetVersion, Project, TrainingRun, User
from omnitrain.services import cleanup, storage


@pytest.fixture
def calls(monkeypatch):
    """Record every storage delete instead of touching S3."""
    recorded: list[tuple] = []
    monkeypatch.setattr(storage, "delete_file", lambda b, k: recorded.append(("file", b, k)))
    monkeypatch.setattr(storage, "delete_files", lambda b, ks: recorded.append(("files", b, tuple(sorted(ks)))))
    monkeypatch.setattr(storage, "delete_prefix", lambda b, p: recorded.append(("prefix", b, p)))
    return recorded


async def test_version_cleanup_deletes_snapshot_objects_but_is_a_noop_for_the_draft(calls):
    vid = uuid.uuid4()
    await cleanup.cleanup_version_storage(vid, None)
    assert calls == []
    await cleanup.cleanup_version_storage(vid, "v1")
    assert sorted(calls) == sorted(
        [
            ("file", "theseus-datasets", f"snapshots/{vid}/dataset.parquet"),
            ("file", "theseus-datasets", f"snapshots/{vid}/manifest.json"),
            ("prefix", "theseus-datasets", f"snapshots/{vid}/preprocessed/"),  # replacements built with the snapshot
            ("prefix", "theseus-datasets", f"snapshots/{vid}/augmented/"),  # copies built with the snapshot
            ("prefix", "theseus-datasets", f"snapshots/{vid}/exports/"),  # dataset exports of the snapshot
            # ...and the cached thumbnails of every item under the snapshot, one prefix per size
            *[
                ("prefix", "theseus-datasets", f"thumbnails/{size}/snapshots/{vid}/")
                for size in storage.THUMBNAIL_SIZES
            ],
        ]
    )


async def test_failed_delete_is_swallowed_and_does_not_stop_the_rest(monkeypatch):
    seen = []

    def flaky(bucket, key):
        seen.append(key)
        raise RuntimeError("boom")

    monkeypatch.setattr(storage, "delete_file", flaky)
    monkeypatch.setattr(storage, "delete_prefix", flaky)  # same (bucket, key-or-prefix) shape
    await cleanup.cleanup_version_storage(uuid.uuid4(), "v1")  # must not raise
    # parquet, manifest, the preprocessed/augmented/exports prefixes and one thumbnail prefix per size: all attempted
    assert len(seen) == 5 + len(storage.THUMBNAIL_SIZES)


async def _seed_project(s):
    user = User(name="U", email=f"{uuid.uuid4()}@x.co", password_hash="x")
    s.add(user)
    await s.flush()
    project = Project(user_id=user.id, name="p", task="image_classification")
    s.add(project)
    await s.flush()
    s.add(Dataset(project_id=project.id, modality="vision"))
    await s.flush()
    return project


async def test_project_cleanup_covers_pool_snapshots_and_runs(db, calls):
    async with db() as s:
        project = await _seed_project(s)
        draft = DatasetVersion(dataset_id=project.id, version_tag=None, status="draft")
        snapshot = DatasetVersion(dataset_id=project.id, version_tag="v1", status="ready")
        s.add_all([draft, snapshot])
        s.add_all(
            [
                DatasetItem(dataset_id=project.id, storage_url="pool/p/ab/abc.png", content_hash="a" * 64),
                DatasetItem(dataset_id=project.id, storage_url="pool/p/cd/cde.png", content_hash="b" * 64),
                DatasetItem(dataset_id=project.id, storage_url=None, content_hash="c" * 64),  # inline text: no object
            ]
        )
        await s.flush()
        run = TrainingRun(project_id=project.id, dataset_version_id=snapshot.id, name="r", hyperparameters={})
        s.add(run)
        await s.flush()
        await s.commit()
        pid, rid, sid = project.id, run.id, snapshot.id

    async with db() as s:
        await cleanup.cleanup_project_storage(s, pid)

    assert ("files", "theseus-datasets", ("pool/p/ab/abc.png", "pool/p/cd/cde.png")) in calls
    assert ("file", "theseus-datasets", f"snapshots/{sid}/dataset.parquet") in calls
    assert ("prefix", "theseus-training", f"{rid}/results/") in calls
    assert ("prefix", "theseus-training", f"{rid}/evaluation/") in calls
    assert ("prefix", "theseus-models", f"{rid}/") in calls
    assert ("prefix", "theseus-datasets", f"snapshots/{sid}/preprocessed/") in calls
    assert ("prefix", "theseus-datasets", f"snapshots/{sid}/augmented/") in calls
    assert ("prefix", "theseus-datasets", f"snapshots/{sid}/exports/") in calls
    # a deleted project leaves no cached thumbnails behind, of pool items or of snapshot copies
    for size in storage.THUMBNAIL_SIZES:
        assert ("prefix", "theseus-datasets", f"thumbnails/{size}/pool/{pid}/") in calls
        assert ("prefix", "theseus-datasets", f"thumbnails/{size}/snapshots/{sid}/") in calls
    # only the real snapshot has snapshot objects (parquet, manifest, preprocessed/augmented copies, exports and their
    # thumbnails); the draft has none
    assert sum(1 for c in calls if "snapshots/" in str(c[2])) == 5 + len(storage.THUMBNAIL_SIZES)


async def test_run_cleanup_removes_only_that_runs_objects(db, calls):
    async with db() as s:
        project = await _seed_project(s)
        version = DatasetVersion(dataset_id=project.id, version_tag="v1", status="ready")
        s.add(version)
        await s.flush()
        run_a = TrainingRun(project_id=project.id, dataset_version_id=version.id, name="a", hyperparameters={})
        run_b = TrainingRun(project_id=project.id, dataset_version_id=version.id, name="b", hyperparameters={})
        s.add_all([run_a, run_b])
        await s.commit()
        run_a_id, run_b_id = run_a.id, run_b.id

    await cleanup.cleanup_run_storage(run_a_id)
    assert ("prefix", "theseus-models", f"{run_a_id}/") in calls
    assert ("prefix", "theseus-training", f"{run_a_id}/results/") in calls
    assert not any(str(run_b_id) in str(c) for c in calls)
