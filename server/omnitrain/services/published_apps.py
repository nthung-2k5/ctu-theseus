"""Hosted apps: a run's Progressive Web App served by this server at a public link.

The export formats are bundles someone downloads and sets up themselves. A hosted app is for the people who will not:
the owner switches it on, and anyone with the link opens the app on a phone or computer and installs it from the
browser. Inference still runs on their device (the PWA is the `pwa_app` export, unchanged); the server only hands out
its files, once per device, since the app's service worker caches them.

- The link's token (`published_apps.token`, random) is the only key. Whoever has it can open the app and so download
  the model; a new link replaces the token, unpublishing deletes the row. A device that already installed the app keeps
  its offline copy: that cannot be taken back.
- The app is served from its own origin (`OMNITRAIN_APPS_URL`), never the web app's, so a hosted page can never act
  with a signed-in user's cookies. Outside development, no such origin means no hosted apps.
- The files are the ready `pwa_app` export's zip, unpacked once into `apps_dir()/{token}/`. In deploy/ Caddy serves
  that folder itself and only asks the API (`api/routers/hosted_apps.py`) when a folder is missing, so the API process
  is not tied up sending models. The folder is a cache: the reaper deletes one whose token is no longer published.
"""

import asyncio
import logging
import os
import secrets
import shutil
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from omnitrain.core import constants as C
from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import ModelExport, Project, PublishedApp, TrainingRun
from omnitrain.domain.task_registry import find_task_descriptor
from omnitrain.jobs.dispatcher import nudge
from omnitrain.plugins.backends.registry import find_backend
from omnitrain.plugins.export.registry import list_export_formats
from omnitrain.services import storage
from omnitrain.settings import get_settings

logger = logging.getLogger(__name__)

PWA_FORMAT = "pwa_app"
# A token is 22 URL-safe characters (128 random bits); the route refuses anything else before touching the database.
TOKEN_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"
_TMP_PREFIX = ".unpack-"
# A half-unpacked folder older than this belongs to a request that died; the reaper removes it.
_TMP_MAX_AGE_SECONDS = 600

AppStatus = Literal["building", "ready", "failed"]
_IN_PROGRESS = ("pending", "converting", "assembling")


def new_token() -> str:
    return secrets.token_urlsafe(16)


def apps_dir() -> Path:
    settings = get_settings()
    return settings.apps_dir or settings.temp_dir / "published-apps"


def apps_origin() -> str | None:
    """The origin hosted apps are served from, or None when this server offers none."""
    settings = get_settings()
    if settings.apps_url:
        return settings.apps_url.rstrip("/")
    if settings.is_development:
        # The API's own port: another origin than the web app's in development, and localhost is a secure context,
        # so the service worker and the install prompt work.
        return f"http://localhost:{settings.port}"
    return None


def app_url(token: str) -> str | None:
    origin = apps_origin()
    return f"{origin}/apps/{token}/" if origin else None


async def unavailable_reason(session: AsyncSession, run: TrainingRun) -> str | None:
    """Why this run cannot be shared as an app, or None when it can."""
    if apps_origin() is None:
        return "Hosted apps are not set up on this server: an administrator has to set OMNITRAIN_APPS_URL."
    if run.status != "succeeded":
        return "The run has to finish successfully first."
    project = await session.get(Project, run.project_id)
    backend = find_backend(run.backend)
    task = find_task_descriptor(project.task) if project else None
    if backend is None or task is None:
        return "This model cannot be turned into an app."
    if not any(f.id == PWA_FORMAT for f in list_export_formats(task, backend)):
        return "This kind of model has no app yet, or an administrator has switched the app off."
    return None


@dataclass
class AppState:
    row: PublishedApp
    status: AppStatus
    failed_message: str | None


def _status(export: ModelExport | None) -> tuple[AppStatus, str | None]:
    if export is None or export.status == "failed":
        return "failed", (export.failed_message if export else None) or "The app could not be built."
    return ("ready", None) if export.status == "ready" else ("building", None)


async def get_state(session: AsyncSession, run_id: uuid.UUID) -> AppState | None:
    row = (await session.execute(sa.select(PublishedApp).where(PublishedApp.run_id == run_id))).scalar_one_or_none()
    if row is None:
        return None
    status, message = _status(await session.get(ModelExport, row.export_id))
    return AppState(row, status, message)


async def _pwa_export(session: AsyncSession, run: TrainingRun, user_id: uuid.UUID) -> ModelExport:
    """The run's ready `pwa_app` export, else one still building, else a new one queued now."""
    exports = (
        (
            await session.execute(
                sa.select(ModelExport)
                .where(ModelExport.run_id == run.id, ModelExport.format == PWA_FORMAT)
                .order_by(ModelExport.created_at.desc(), ModelExport.id.desc())
            )
        )
        .scalars()
        .all()
    )
    found = next((e for e in exports if e.status == "ready"), None) or next(
        (e for e in exports if e.status in _IN_PROGRESS), None
    )
    if found is not None:
        return found
    export = ModelExport(run_id=run.id, user_id=user_id, format=PWA_FORMAT, status="pending")
    session.add(export)
    await session.flush()
    nudge("export")
    return export


async def publish(session: AsyncSession, run: TrainingRun, user_id: uuid.UUID) -> AppState:
    """Publish the run's app, or keep the one already published. A failed build is queued again."""
    state = await get_state(session, run.id)
    if state is not None and state.status != "failed":
        return state
    export = await _pwa_export(session, run, user_id)
    if state is None:
        row = PublishedApp(run_id=run.id, user_id=user_id, token=new_token(), export_id=export.id)
        session.add(row)
    else:
        row = state.row
        row.export_id = export.id
    await session.commit()
    await session.refresh(row)
    return await get_state(session, run.id)  # type: ignore[return-value]


async def new_link(session: AsyncSession, state: AppState) -> AppState:
    """Replace the link: the old one stops working at once (devices that installed the app keep their copy)."""
    old = state.row.token
    state.row.token = new_token()
    await session.commit()
    await asyncio.to_thread(remove_folder, old)
    return await get_state(session, state.row.run_id)  # type: ignore[return-value]


async def unpublish(session: AsyncSession, state: AppState) -> None:
    token = state.row.token
    await session.delete(state.row)
    await session.commit()
    await asyncio.to_thread(remove_folder, token)


# -- Serving ---------------------------------------------------------------------------------------


async def ready_export_for_token(session: AsyncSession, token: str) -> tuple[ModelExport | None, bool]:
    """(the export to serve, whether the token is published at all). The export is None until it is ready."""
    row = (await session.execute(sa.select(PublishedApp).where(PublishedApp.token == token))).scalar_one_or_none()
    if row is None:
        return None, False
    export = await session.get(ModelExport, row.export_id)
    if export is None or export.status != "ready" or not export.bundle_key:
        return None, True
    return export, True


_locks: dict[str, asyncio.Lock] = {}


async def materialize(token: str, export: ModelExport) -> Path:
    """The app's folder, unpacking the export's zip into it first if it is not there yet."""
    folder = apps_dir() / token
    if folder.is_dir():
        return folder
    lock = _locks.setdefault(token, asyncio.Lock())
    async with lock:
        if not folder.is_dir():
            await asyncio.to_thread(_unpack, export.bundle_key, folder)
    _locks.pop(token, None)
    return folder


def _unpack(bundle_key: str, folder: Path) -> None:
    root = folder.parent
    root.mkdir(parents=True, exist_ok=True)
    work = root / f"{_TMP_PREFIX}{folder.name}-{uuid.uuid4().hex}"
    zip_path = work.with_suffix(".zip")
    try:
        storage.download_file(C.BUCKET_MODELS, bundle_key, str(zip_path))
        with zipfile.ZipFile(zip_path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            needed = sum(m.file_size for m in members)
            if storage.free_bytes(root) < needed * 2:
                raise OSError(f"Not enough free disk space to unpack the app ({needed} bytes)")
            for member in members:
                relative = safe_relative_path(member.filename)
                if relative is None:
                    raise ValueError(f"Refusing a bundle member outside the app folder: {member.filename!r}")
                target = work.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
        try:
            os.replace(work, folder)
        except OSError:
            if not folder.is_dir():  # someone else finishing first is fine; anything else is not
                raise
    finally:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def safe_relative_path(name: str) -> PurePosixPath | None:
    """`name` as a path inside the app folder, or None if it is absolute or climbs out of it."""
    path = PurePosixPath(name.replace("\\", "/"))
    if not name or path.is_absolute() or any(p in ("..", "") for p in path.parts) or ":" in path.parts[0]:
        return None
    return path


def file_in(folder: Path, path: str) -> Path | None:
    """The file a request path names inside the app folder (a folder means its index.html), or None."""
    relative = safe_relative_path(path + "index.html" if path == "" or path.endswith("/") else path)
    if relative is None:
        return None
    target = folder.joinpath(*relative.parts)
    return target if target.is_file() else None


def remove_folder(token: str) -> None:
    shutil.rmtree(apps_dir() / token, ignore_errors=True)


async def remove_unpublished_folders() -> int:
    """Delete every unpacked app whose token is no longer published (unpublished, a new link, a deleted run or
    project) and every unpack a dead request left behind. Returns how many were removed."""
    root = apps_dir()
    if not root.is_dir():
        return 0
    async with get_sessionmaker()() as s:
        tokens = set((await s.execute(sa.select(PublishedApp.token))).scalars().all())

    def sweep() -> int:
        removed = 0
        now = time.time()
        for entry in root.iterdir():
            if entry.name.startswith(_TMP_PREFIX):
                if now - entry.stat().st_mtime < _TMP_MAX_AGE_SECONDS:
                    continue
            elif entry.name in tokens:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
        return removed

    return await asyncio.to_thread(sweep)
