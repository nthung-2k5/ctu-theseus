"""Liveness and readiness, at the root (not under /api, so the public proxy does not expose them)."""

import asyncio
from collections.abc import Awaitable

import sqlalchemy as sa
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from omnitrain.db.base import get_sessionmaker
from omnitrain.events import get_event_writer
from omnitrain.jobs.dispatcher import get_dispatcher
from omnitrain.services import storage

router = APIRouter(tags=["health"])

DATABASE_TIMEOUT_SECONDS = 2.0
STORAGE_TIMEOUT_SECONDS = 3.0


@router.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    """Liveness probe. Aspire waits on this before starting dependents, so it must not touch the DB."""
    return {"status": "healthy"}


async def _database() -> None:
    async with get_sessionmaker()() as session:
        await session.execute(sa.text("SELECT 1"))


async def _storage() -> None:
    await asyncio.get_running_loop().run_in_executor(None, storage.check_buckets, STORAGE_TIMEOUT_SECONDS)


async def _check(probe: Awaitable[None], timeout: float) -> str:
    try:
        await asyncio.wait_for(probe, timeout)
    except TimeoutError:
        return f"no answer within {timeout:g} s"
    except Exception as e:
        # The type only: an error message can carry a connection string.
        return type(e).__name__
    return "ok"


def _event_writer() -> str:
    try:
        return "ok" if get_event_writer().is_running else "stopped"
    except RuntimeError:
        return "not started"


def _dispatcher() -> str:
    dispatcher = get_dispatcher()
    if dispatcher is None:
        return "not started"
    dead = dispatcher.dead_lanes()
    return "ok" if not dead else f"stopped lanes: {', '.join(dead)}"


def _reaper(request: Request) -> str:
    task = getattr(request.app.state, "reaper", None)
    if task is None:
        return "not started"
    return "stopped" if task.done() else "ok"


@router.get("/ready", include_in_schema=False)
async def ready(request: Request) -> JSONResponse:
    """200 when this instance can do its work: reach the database and object store, record run events, claim jobs and
    clean up after them. 503 otherwise, naming the failing check."""
    database, objects = await asyncio.gather(
        _check(_database(), DATABASE_TIMEOUT_SECONDS), _check(_storage(), STORAGE_TIMEOUT_SECONDS)
    )
    checks = {
        "database": database,
        "storage": objects,
        "eventWriter": _event_writer(),
        "dispatcher": _dispatcher(),
        "reaper": _reaper(request),
    }
    ok = all(result == "ok" for result in checks.values())
    return JSONResponse({"status": "ready" if ok else "not ready", "checks": checks}, status_code=200 if ok else 503)
