"""The dataset export routes: listing formats, starting an export of a ready snapshot, and downloading it."""

import uuid

import sqlalchemy as sa

from omnitrain.db.models import Dataset, DatasetExport, DatasetVersion, Project
from omnitrain.services import plugin_settings, storage


async def a_snapshot(
    db, user_id: str, task: str = "image_classification", status: str = "ready", tag: str | None = "v1"
):
    async with db() as s:
        project = Project(user_id=uuid.UUID(user_id), name="p", task=task)
        s.add(project)
        await s.flush()
        s.add(Dataset(project_id=project.id, modality="vision"))
        await s.flush()
        version = DatasetVersion(dataset_id=project.id, version_tag=tag, status=status if tag else "draft")
        s.add(version)
        await s.commit()
        return version.id


async def test_formats_are_the_ones_that_suit_the_snapshot(db, new_user):
    client = await new_user()
    version = await a_snapshot(db, client.user_id, task="object_detection")
    r = await client.get("/api/dataset-export-formats", params={"versionId": str(version)})
    assert r.status_code == 200, r.text
    assert [f["id"] for f in r.json()["formats"]] == ["table", "yolo", "coco", "huggingface", "raw"]
    assert len((await client.get("/api/dataset-export-formats")).json()["formats"]) == 5


async def test_an_export_is_queued_and_listed_newest_first(db, new_user):
    client = await new_user()
    version = await a_snapshot(db, client.user_id)
    first = await client.post(f"/api/versions/{version}/exports", json={"format": "table"})
    second = await client.post(f"/api/versions/{version}/exports", json={"format": "raw", "includeAugmented": True})
    assert (first.status_code, second.status_code) == (202, 202), first.text + second.text

    listed = (await client.get(f"/api/versions/{version}/exports")).json()["exports"]
    assert [(e["format"], e["status"], e["options"]) for e in listed] == [
        ("raw", "pending", {"includeAugmented": True}),
        ("table", "pending", {"includeAugmented": False}),
    ]
    one = await client.get(f"/api/dataset-exports/{first.json()['exportId']}")
    assert one.json()["export"]["versionId"] == str(version)


async def test_what_cannot_be_exported_is_refused(db, new_user):
    client = await new_user()
    building = await a_snapshot(db, client.user_id, status="building")
    draft = await a_snapshot(db, client.user_id, tag=None)
    ready = await a_snapshot(db, client.user_id)
    for version, body, status in [
        (building, {"format": "table"}, 409),
        (draft, {"format": "table"}, 409),
        (ready, {"format": "nope"}, 400),
        (ready, {"format": "coco"}, 400),  # detection only
    ]:
        r = await client.post(f"/api/versions/{version}/exports", json=body)
        assert r.status_code == status, (body, r.text)

    async with db() as s:
        await plugin_settings.set_enabled(
            s, kind="dataset_export_format", plugin_id="table", task=None, enabled=False, user_id=None
        )
    r = await client.post(f"/api/versions/{ready}/exports", json={"format": "table"})
    assert r.status_code == 400 and "disabled" in r.text
    listed = (await client.get("/api/dataset-export-formats", params={"versionId": str(ready)})).json()["formats"]
    assert "table" not in [f["id"] for f in listed]


async def test_someone_else_s_snapshot_is_not_theirs_to_export(db, new_user):
    owner, other = await new_user(), await new_user()
    version = await a_snapshot(db, owner.user_id)
    created = await owner.post(f"/api/versions/{version}/exports", json={"format": "table"})
    export_id = created.json()["exportId"]
    for r in [
        await other.post(f"/api/versions/{version}/exports", json={"format": "table"}),
        await other.get(f"/api/versions/{version}/exports"),
        await other.get(f"/api/dataset-exports/{export_id}"),
        await other.get(f"/api/dataset-exports/{export_id}/download"),
        await other.get("/api/dataset-export-formats", params={"versionId": str(version)}),
    ]:
        assert r.status_code == 403, r.text


async def test_download_redirects_to_the_zip_once_it_is_ready(db, new_user, monkeypatch):
    client = await new_user()
    version = await a_snapshot(db, client.user_id)
    created = await client.post(f"/api/versions/{version}/exports", json={"format": "table"})
    export_id = created.json()["exportId"]
    assert (await client.get(f"/api/dataset-exports/{export_id}/download")).status_code == 404

    async with db() as s:
        await s.execute(
            sa.update(DatasetExport)
            .where(DatasetExport.id == uuid.UUID(export_id))
            .values(status="ready", bundle_key="snapshots/v/exports/e.zip")
        )
        await s.commit()
    monkeypatch.setattr(storage, "get_download_url", lambda bucket, key: f"https://s3.test/{bucket}/{key}")
    r = await client.get(f"/api/dataset-exports/{export_id}/download")
    assert r.status_code == 302
    assert r.headers["location"] == "https://s3.test/theseus-datasets/snapshots/v/exports/e.zip"
