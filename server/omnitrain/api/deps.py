"""FastAPI dependencies: authentication, ownership checks, rate limiting and the CSRF origin check.

Three auth surfaces stay distinct:
  * current_user_id  - browser session (JWT access cookie), for everything under /api
  * ApiKeyUserId     - bearer API key, for the hosted prediction API under /api/v1
  * WorkerDep        - bearer worker token, for remote training workers under /api/worker

Ownership dependencies all follow one pattern: load the entity together with its project ->
404 if missing -> 403 if the project belongs to someone else -> hand the entity to the handler.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import urlparse

import sqlalchemy as sa
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from omnitrain.auth import rate_limit
from omnitrain.auth.api_keys import hash_api_key
from omnitrain.auth.jwt import InvalidToken, decode_access_token
from omnitrain.auth.worker_tokens import hash_worker_token
from omnitrain.db.base import get_session, get_sessionmaker
from omnitrain.db.models import (
    Annotation,
    ApiKey,
    DatasetExport,
    DatasetItem,
    DatasetVersion,
    ModelExport,
    Project,
    Sweep,
    TrainingRun,
    TrainingWorker,
    User,
)
from omnitrain.settings import get_settings

logger = logging.getLogger(__name__)

ACCESS_COOKIE = "access_token"
REFRESH_COOKIE = "refresh_token"

API_KEY_RATE_LIMIT_MAX = 60
API_KEY_RATE_LIMIT_WINDOW_SECONDS = 60

SessionDep = Annotated[AsyncSession, Depends(get_session)]


# -- Rate limiting ---------------------------------------------------------------------------


def enforce_rate_limit(
    key: str, max_requests: int, window_seconds: float, message: str = "Rate limit exceeded: try again shortly"
) -> rate_limit.RateLimitResult:
    """Count one request against `key`, and answer 429 when that is over the limit."""
    rl = rate_limit.check(key, max_requests, window_seconds)
    if not rl.allowed:
        raise HTTPException(
            429,
            message,
            headers={
                "Retry-After": str(rl.retry_after),
                "X-RateLimit-Limit": str(rl.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
    return rl


def client_ip(request: Request) -> str:
    """The caller's address. Behind a trusted proxy (FORWARDED_ALLOW_IPS) uvicorn has already replaced the proxy's
    address with the one it forwarded; X-Forwarded-For is never read here, since anyone can send it."""
    return request.client.host if request.client else "unknown"


# -- Browser session -------------------------------------------------------------------------


async def current_user_id(request: Request) -> uuid.UUID:
    token = request.cookies.get(ACCESS_COOKIE)
    if not token:
        raise HTTPException(401, "Not authenticated")
    try:
        return decode_access_token(token)
    except InvalidToken:
        raise HTTPException(401, "Invalid or expired session") from None


UserId = Annotated[uuid.UUID, Depends(current_user_id)]


async def require_admin(user_id: UserId, session: SessionDep) -> uuid.UUID:
    """Guard for /api/admin. The role is read from the database on every call rather than carried in
    the JWT, so promoting, demoting or disabling someone takes effect on their very next request."""
    user = await session.get(User, user_id)
    if user is None or user.disabled_at is not None:
        raise HTTPException(401, "Invalid or expired session")
    if user.role != "admin":
        raise HTTPException(403, "Admin access required")
    return user_id


AdminId = Annotated[uuid.UUID, Depends(require_admin)]

_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
# Routes authenticated by a bearer token only (never a cookie), so there is nothing for a hostile page to ride on.
_BEARER_ONLY_PREFIXES = ("/api/v1/", "/api/worker/")


async def verify_origin(request: Request) -> None:
    """CSRF defence for cookie auth: SameSite=Lax plus an Origin check on unsafe methods.

    A content-type check would not be enough: uploads are multipart/form-data, a CORS-simple
    type that a hostile page can submit cross-site. Bearer-token routes are exempt because a
    browser never attaches those credentials on its own.
    """
    if request.method not in _UNSAFE_METHODS or request.url.path.startswith(_BEARER_ONLY_PREFIXES):
        return
    origin = request.headers.get("origin")
    if not origin:
        return  # Browsers always send Origin on cross-site unsafe requests, so no Origin means non-browser.
    host = urlparse(origin).netloc
    allowed_hosts = {request.headers.get("x-forwarded-host"), request.headers.get("host")}
    if host in allowed_hosts or origin.rstrip("/") in get_settings().allowed_origin_list:
        return
    raise HTTPException(403, "Cross-origin request blocked")


# -- Ownership -------------------------------------------------------------------------------


async def _owned(session: AsyncSession, user_id: uuid.UUID, stmt: sa.Select, not_found: str):
    row = (await session.execute(stmt)).first()
    if row is None:
        raise HTTPException(404, not_found)
    entity, project = row[0], row[-1]
    if project.user_id != user_id:
        raise HTTPException(403, "Unauthorized")
    return entity, project


async def owned_project(project_id: uuid.UUID, user_id: UserId, session: SessionDep) -> Project:
    project = await session.get(Project, project_id)
    if project is None:
        raise HTTPException(404, "Project not found")
    if project.user_id != user_id:
        raise HTTPException(403, "Unauthorized")
    return project


async def owned_version(version_id: uuid.UUID, user_id: UserId, session: SessionDep) -> DatasetVersion:
    stmt = (
        sa.select(DatasetVersion, Project)
        .join(Project, Project.id == DatasetVersion.dataset_id)
        .where(DatasetVersion.id == version_id)
    )
    return (await _owned(session, user_id, stmt, "Version not found"))[0]


async def owned_sweep(sweep_id: uuid.UUID, user_id: UserId, session: SessionDep) -> Sweep:
    stmt = sa.select(Sweep, Project).join(Project, Project.id == Sweep.project_id).where(Sweep.id == sweep_id)
    return (await _owned(session, user_id, stmt, "Sweep not found"))[0]


def _run_stmt(run_id: uuid.UUID) -> sa.Select:
    return (
        sa.select(TrainingRun, Project)
        .join(Project, Project.id == TrainingRun.project_id)
        .where(TrainingRun.id == run_id)
    )


async def owned_run(run_id: uuid.UUID, user_id: UserId, session: SessionDep) -> TrainingRun:
    return (await _owned(session, user_id, _run_stmt(run_id), "Training run not found"))[0]


async def owned_item(item_id: uuid.UUID, user_id: UserId, session: SessionDep) -> DatasetItem:
    stmt = (
        sa.select(DatasetItem, Project)
        .join(Project, Project.id == DatasetItem.dataset_id)
        .where(DatasetItem.id == item_id)
    )
    return (await _owned(session, user_id, stmt, "Item not found"))[0]


async def owned_annotation(annotation_id: uuid.UUID, user_id: UserId, session: SessionDep) -> Annotation:
    stmt = (
        sa.select(Annotation, Project)
        .join(DatasetItem, DatasetItem.id == Annotation.item_id)
        .join(Project, Project.id == DatasetItem.dataset_id)
        .where(Annotation.id == annotation_id)
    )
    return (await _owned(session, user_id, stmt, "Annotation not found"))[0]


async def owned_export(export_id: uuid.UUID, user_id: UserId, session: SessionDep) -> ModelExport:
    stmt = (
        sa.select(ModelExport, Project)
        .join(TrainingRun, TrainingRun.id == ModelExport.run_id)
        .join(Project, Project.id == TrainingRun.project_id)
        .where(ModelExport.id == export_id)
    )
    return (await _owned(session, user_id, stmt, "Export not found"))[0]


async def owned_dataset_export(export_id: uuid.UUID, user_id: UserId, session: SessionDep) -> DatasetExport:
    stmt = (
        sa.select(DatasetExport, Project)
        .join(DatasetVersion, DatasetVersion.id == DatasetExport.version_id)
        .join(Project, Project.id == DatasetVersion.dataset_id)
        .where(DatasetExport.id == export_id)
    )
    return (await _owned(session, user_id, stmt, "Dataset export not found"))[0]


@dataclass
class DraftContext:
    draft: DatasetVersion
    project: Project


async def owned_draft(project_id: uuid.UUID, user_id: UserId, session: SessionDep) -> DraftContext:
    """The mutable draft version of a project, together with the project, in one query."""
    stmt = (
        sa.select(DatasetVersion, Project)
        .join(Project, Project.id == DatasetVersion.dataset_id)
        .where(DatasetVersion.dataset_id == project_id, DatasetVersion.version_tag.is_(None))
    )
    draft, project = await _owned(session, user_id, stmt, "Draft dataset not found")
    return DraftContext(draft, project)


ProjectDep = Annotated[Project, Depends(owned_project)]
VersionDep = Annotated[DatasetVersion, Depends(owned_version)]
SweepDep = Annotated[Sweep, Depends(owned_sweep)]
RunDep = Annotated[TrainingRun, Depends(owned_run)]
ItemDep = Annotated[DatasetItem, Depends(owned_item)]
AnnotationDep = Annotated[Annotation, Depends(owned_annotation)]
ExportDep = Annotated[ModelExport, Depends(owned_export)]
DatasetExportDep = Annotated[DatasetExport, Depends(owned_dataset_export)]
DraftDep = Annotated[DraftContext, Depends(owned_draft)]


# -- API keys (hosted prediction API) --------------------------------------------------------

_background: set[asyncio.Task] = set()


async def _touch_key(key_id: uuid.UUID) -> None:
    """Best-effort last_used_at bump on its own session; a failure must never block the request."""
    try:
        async with get_sessionmaker()() as s:
            await s.execute(sa.update(ApiKey).where(ApiKey.id == key_id).values(last_used_at=sa.func.now()))
            await s.commit()
    except Exception:
        logger.debug("Could not update last_used_at for api key %s", key_id, exc_info=True)


async def current_api_key_user(request: Request, response: Response, session: SessionDep) -> uuid.UUID:
    header = request.headers.get("authorization", "")
    raw = header[len("Bearer ") :] if header.startswith("Bearer ") else None
    if not raw:
        raise HTTPException(401, "Missing API key: send it as an Authorization Bearer header")

    key_hash = hash_api_key(raw)
    # Throttle before touching Postgres, keyed by the hash (never the raw secret), whether or
    # not the key turns out to be valid.
    rl = enforce_rate_limit(key_hash, API_KEY_RATE_LIMIT_MAX, API_KEY_RATE_LIMIT_WINDOW_SECONDS)
    response.headers["X-RateLimit-Limit"] = str(rl.limit)
    response.headers["X-RateLimit-Remaining"] = str(rl.remaining)

    key = (
        await session.execute(sa.select(ApiKey).where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None)))
    ).scalar_one_or_none()
    if key is None:
        raise HTTPException(401, "Invalid or revoked API key")

    task = asyncio.create_task(_touch_key(key.id))
    _background.add(task)
    task.add_done_callback(_background.discard)
    return key.user_id


ApiKeyUserId = Annotated[uuid.UUID, Depends(current_api_key_user)]


async def api_key_run(run_id: uuid.UUID, user_id: ApiKeyUserId, session: SessionDep) -> TrainingRun:
    return (await _owned(session, user_id, _run_stmt(run_id), "Training run not found"))[0]


ApiKeyRunDep = Annotated[TrainingRun, Depends(api_key_run)]


# -- Remote training workers -----------------------------------------------------------------


@dataclass(frozen=True)
class WorkerIdentity:
    """Who a worker token belongs to. Plain values rather than the ORM row, whose session is already closed."""

    id: uuid.UUID
    name: str
    enabled: bool


async def current_worker(request: Request) -> WorkerIdentity:
    """The worker the bearer token belongs to. Every call counts as a sign of life: `last_seen_at` is what makes a
    worker "online" for the queue (jobs/queue.py), so it is bumped here, before the handler runs.

    A disabled worker still authenticates (it may be finishing a run an admin has not cancelled); the claim route is
    where `enabled` stops it taking new work. A revoked one is refused outright.
    """
    header = request.headers.get("authorization", "")
    raw = header[len("Bearer ") :] if header.startswith("Bearer ") else None
    if not raw:
        raise HTTPException(401, "Missing worker token: send it as an Authorization Bearer header")
    async with get_sessionmaker()() as s:
        row = (
            await s.execute(
                sa.update(TrainingWorker)
                .where(TrainingWorker.token_hash == hash_worker_token(raw), TrainingWorker.revoked_at.is_(None))
                .values(last_seen_at=sa.func.now())
                .returning(TrainingWorker.id, TrainingWorker.name, TrainingWorker.enabled)
            )
        ).first()
        await s.commit()
    if row is None:
        raise HTTPException(401, "Invalid or revoked worker token")
    return WorkerIdentity(*row)


WorkerDep = Annotated[WorkerIdentity, Depends(current_worker)]


async def worker_run(run_id: uuid.UUID, worker: WorkerDep, session: SessionDep) -> TrainingRun:
    """A run that THIS worker claimed. Anyone else's (or an unknown id) is a 404, never a 403."""
    run = (
        await session.execute(
            sa.select(TrainingRun).where(TrainingRun.id == run_id, TrainingRun.worker_id == worker.id)
        )
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(404, "Training run not found")
    return run


WorkerRunDep = Annotated[TrainingRun, Depends(worker_run)]
