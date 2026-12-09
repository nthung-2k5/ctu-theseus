"""Hosted apps: publishing a run's PWA at a public link, serving its files, and taking the link away."""

import io
import os
import time
import uuid
import zipfile

import pytest
import sqlalchemy as sa

from omnitrain.db.models import ModelExport, Project, PublishedApp, TrainingRun
from omnitrain.services import plugin_settings, published_apps, storage
from omnitrain.settings import get_settings

BUNDLE = {
    "index.html": b"<!doctype html><title>app</title>",
    "app.js": b"console.log('hi')",
    "manifest.webmanifest": b"{}",
    "model.onnx": b"\x08\x08onnx",
    "sample/one.png": b"\x89PNG",
}


@pytest.fixture
def apps_dir(tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "apps_dir", tmp_path / "apps")
    monkeypatch.setattr(settings, "apps_url", None)
    return tmp_path / "apps"


@pytest.fixture
def s3_bundle(monkeypatch):
    """The export bundles 'in S3': download_file writes the zip for a key, and counts the downloads."""
    downloads: list[str] = []

    def download_file(bucket, key, local_path):
        downloads.append(key)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name, data in BUNDLE.items():
                z.writestr(name, data)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(buffer.getvalue())
        return local_path

    monkeypatch.setattr(storage, "download_file", download_file)
    return downloads


async def owned_run(db, make_run, user_id: str, **fields) -> uuid.UUID:
    run_id = await make_run(status="succeeded", **fields)
    async with db() as s:
        project_id = (await s.execute(sa.select(TrainingRun.project_id).where(TrainingRun.id == run_id))).scalar_one()
        await s.execute(sa.update(Project).where(Project.id == project_id).values(user_id=uuid.UUID(user_id)))
        await s.commit()
    return run_id


async def set_export(db, export_id: str, **values) -> None:
    async with db() as s:
        await s.execute(sa.update(ModelExport).where(ModelExport.id == uuid.UUID(export_id)).values(**values))
        await s.commit()


def token_of(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[1]


async def test_publishing_queues_the_pwa_build_and_is_idempotent(db, new_user, make_run, apps_dir):
    client = await new_user()
    run = await owned_run(db, make_run, client.user_id)
    assert (await client.get(f"/api/runs/{run}/app")).json() == {"app": None, "unavailableReason": None}

    first = await client.put(f"/api/runs/{run}/app")
    assert first.status_code == 200, first.text
    app = first.json()["app"]
    assert app["status"] == "building"
    assert app["url"].startswith(f"http://localhost:{get_settings().port}/apps/")
    assert len(token_of(app["url"])) == 22

    again = (await client.put(f"/api/runs/{run}/app")).json()["app"]
    assert again["url"] == app["url"] and again["exportId"] == app["exportId"]
    async with db() as s:
        formats = (await s.execute(sa.select(ModelExport.format).where(ModelExport.run_id == run))).scalars().all()
    assert formats == ["pwa_app"]


async def test_an_existing_pwa_export_is_reused(db, new_user, make_run, make_export, apps_dir):
    client = await new_user()
    run = await owned_run(db, make_run, client.user_id)
    ready, _ = await make_export(status="ready", fmt="pwa_app", run_id=run, bundle_key="b.zip")
    app = (await client.put(f"/api/runs/{run}/app")).json()["app"]
    assert (app["exportId"], app["status"]) == (str(ready), "ready")


async def test_the_files_are_served_once_ready_and_unpacked_only_once(
    db, new_user, make_run, client, apps_dir, s3_bundle
):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    token = token_of(app["url"])

    building = await client.get(f"/apps/{token}/")
    assert building.status_code == 503 and "being prepared" in building.text

    await set_export(db, app["exportId"], status="ready", bundle_key="runs/x/bundle.zip")
    assert (await owner.get(f"/api/runs/{run}/app")).json()["app"]["status"] == "ready"

    page = await client.get(f"/apps/{token}/")
    assert page.status_code == 200 and page.content == BUNDLE["index.html"]
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    assert page.headers["referrer-policy"] == "no-referrer"
    assert page.headers["x-content-type-options"] == "nosniff"
    js = await client.get(f"/apps/{token}/app.js")
    assert js.headers["content-type"].startswith("text/javascript")
    manifest = await client.get(f"/apps/{token}/manifest.webmanifest")
    assert manifest.headers["content-type"] == "application/manifest+json"
    model = await client.get(f"/apps/{token}/model.onnx")
    assert model.content == BUNDLE["model.onnx"]
    assert (await client.get(f"/apps/{token}/sample/one.png")).content == BUNDLE["sample/one.png"]
    assert s3_bundle == ["runs/x/bundle.zip"]  # unpacked on the first request only
    assert (apps_dir / token / "index.html").is_file()

    root = await client.get(f"/apps/{token}", follow_redirects=False)
    assert root.status_code == 308 and root.headers["location"] == f"/apps/{token}/"
    for missing in ("nope.js", "..%2F..%2Fsecret", "%2e%2e/x", "sample/../../x"):
        # The last one is normalised by the client to /apps/x, which is not a token at all.
        assert (await client.get(f"/apps/{token}/{missing}")).status_code in (404, 422), missing


async def test_an_unknown_or_malformed_token_is_not_found(client, db, apps_dir):
    assert (await client.get(f"/apps/{'a' * 22}/")).status_code == 404
    assert (await client.get("/apps/short/")).status_code in (404, 422)
    assert (await client.get("/apps/has.dots.in.it.not.allowed/")).status_code in (404, 422)


async def test_a_new_link_retires_the_old_one_and_its_files(db, new_user, make_run, client, apps_dir, s3_bundle):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    await set_export(db, app["exportId"], status="ready", bundle_key="k.zip")
    old = token_of(app["url"])
    assert (await client.get(f"/apps/{old}/")).status_code == 200

    renewed = (await owner.post(f"/api/runs/{run}/app/new-link")).json()["app"]
    new = token_of(renewed["url"])
    assert new != old and renewed["exportId"] == app["exportId"]
    assert (await client.get(f"/apps/{old}/")).status_code == 404
    assert not (apps_dir / old).exists()
    assert (await client.get(f"/apps/{new}/")).status_code == 200


async def test_unpublishing_takes_the_link_and_the_files_away(db, new_user, make_run, client, apps_dir, s3_bundle):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    await set_export(db, app["exportId"], status="ready", bundle_key="k.zip")
    token = token_of(app["url"])
    assert (await client.get(f"/apps/{token}/")).status_code == 200

    assert (await owner.delete(f"/api/runs/{run}/app")).status_code == 204
    assert (await client.get(f"/apps/{token}/")).status_code == 404
    assert not (apps_dir / token).exists()
    assert (await owner.get(f"/api/runs/{run}/app")).json()["app"] is None
    assert (await owner.delete(f"/api/runs/{run}/app")).status_code == 204  # already gone is fine
    assert (await owner.post(f"/api/runs/{run}/app/new-link")).status_code == 404


async def test_a_failed_build_is_reported_and_publishing_again_retries_it(db, new_user, make_run, apps_dir):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    await set_export(db, app["exportId"], status="failed", failed_message="disk full")
    failed = (await owner.get(f"/api/runs/{run}/app")).json()["app"]
    assert (failed["status"], failed["failedMessage"]) == ("failed", "disk full")

    retried = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    assert retried["status"] == "building" and retried["exportId"] != app["exportId"]
    assert retried["url"] == app["url"]  # the link a user already shared keeps working


async def test_someone_else_s_run_is_not_theirs_to_publish_or_read(db, new_user, make_run, apps_dir):
    owner, other = await new_user(), await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    assert (await other.put(f"/api/runs/{run}/app")).status_code == 403
    assert (await other.get(f"/api/runs/{run}/app")).status_code == 403
    assert (await other.delete(f"/api/runs/{run}/app")).status_code == 403


async def test_what_cannot_be_an_app_is_refused_with_the_reason(db, new_user, make_run, apps_dir, monkeypatch):
    owner = await new_user()
    unfinished = await make_run(status="running")
    async with db() as s:
        await s.execute(
            sa.update(Project)
            .where(
                Project.id == sa.select(TrainingRun.project_id).where(TrainingRun.id == unfinished).scalar_subquery()
            )
            .values(user_id=uuid.UUID(owner.user_id))
        )
        await s.commit()
    r = await owner.put(f"/api/runs/{unfinished}/app")
    assert r.status_code == 409 and "finish" in r.text

    video = await owned_run(db, make_run, owner.user_id, backend="video")
    async with db() as s:
        project = (await s.execute(sa.select(TrainingRun.project_id).where(TrainingRun.id == video))).scalar_one()
        await s.execute(sa.update(Project).where(Project.id == project).values(task="video_classification"))
        await s.commit()
    reason = (await owner.get(f"/api/runs/{video}/app")).json()["unavailableReason"]
    assert reason and "no app" in reason
    assert (await owner.put(f"/api/runs/{video}/app")).status_code == 409

    run = await owned_run(db, make_run, owner.user_id)
    async with db() as s:
        await plugin_settings.set_enabled(
            s, kind="export_format", plugin_id="pwa_app", task=None, enabled=False, user_id=None
        )
    assert "switched the app off" in (await owner.get(f"/api/runs/{run}/app")).json()["unavailableReason"]


async def test_outside_development_hosted_apps_need_their_own_origin(db, new_user, make_run, apps_dir, monkeypatch):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    monkeypatch.setattr(get_settings(), "environment", "production")
    reason = (await owner.get(f"/api/runs/{run}/app")).json()["unavailableReason"]
    assert "OMNITRAIN_APPS_URL" in reason
    assert (await owner.put(f"/api/runs/{run}/app")).status_code == 409

    monkeypatch.setattr(get_settings(), "apps_url", "https://apps.example.com/")
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    assert app["url"].startswith("https://apps.example.com/apps/") and app["url"].endswith("/")


async def test_the_reaper_removes_folders_no_published_link_names(db, new_user, make_run, apps_dir, monkeypatch):
    owner = await new_user()
    run = await owned_run(db, make_run, owner.user_id)
    app = (await owner.put(f"/api/runs/{run}/app")).json()["app"]
    live = token_of(app["url"])
    for name in (live, "a" * 22, ".unpack-old", ".unpack-fresh"):
        (apps_dir / name).mkdir(parents=True)
        (apps_dir / name / "index.html").write_text("x")
    an_hour_ago = time.time() - 3600
    os.utime(apps_dir / ".unpack-old", (an_hour_ago, an_hour_ago))

    assert await published_apps.remove_unpublished_folders() == 2
    assert sorted(p.name for p in apps_dir.iterdir()) == sorted([live, ".unpack-fresh"])

    async with db() as s:  # deleting the run cascades to its published app; the reaper then clears the folder
        await s.execute(sa.delete(TrainingRun).where(TrainingRun.id == run))
        await s.commit()
        assert (await s.execute(sa.select(sa.func.count()).select_from(PublishedApp))).scalar_one() == 0
    assert await published_apps.remove_unpublished_folders() == 1
    assert [p.name for p in apps_dir.iterdir()] == [".unpack-fresh"]


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("index.html", True),
        ("sample/a.png", True),
        ("../x", False),
        ("a/../../x", False),
        ("/etc/passwd", False),
        ("C:/x", False),
        ("a//b", True),
        ("", False),
    ],
)
def test_bundle_member_paths_stay_inside_the_app_folder(name, ok):
    assert (published_apps.safe_relative_path(name) is not None) is ok
