"""/health is liveness only; /ready says whether this instance can actually work, naming what cannot."""

import asyncio

import pytest

from omnitrain.api.routers import health as health_routes
from omnitrain.jobs import queue
from omnitrain.jobs.dispatcher import Dispatcher, Lane, set_dispatcher
from omnitrain.services import storage


async def _noop(job_id) -> None:
    pass


@pytest.fixture
async def working(app, monkeypatch):
    """The test app with what the lifespan would start: a dispatcher, the reaper, and a reachable store."""
    monkeypatch.setattr(storage, "check_buckets", lambda timeout: None)
    dispatcher = Dispatcher([Lane("export", queue.EXPORT, 1, _noop)], poll_interval=0.05)
    await dispatcher.start()
    set_dispatcher(dispatcher)
    reaper = asyncio.create_task(asyncio.sleep(3600))
    app.state.reaper = reaper
    yield dispatcher
    reaper.cancel()
    await dispatcher.stop(timeout=1)
    set_dispatcher(None)


async def test_ready_when_everything_works(client, working):
    r = await client.get("/ready")
    assert r.status_code == 200, r.text
    assert r.json() == {
        "status": "ready",
        "checks": {"database": "ok", "storage": "ok", "eventWriter": "ok", "dispatcher": "ok", "reaper": "ok"},
    }


async def test_it_names_what_is_broken(client, working, app, monkeypatch):
    def unreachable(timeout):
        raise ConnectionError("s3://user:secret@store")

    monkeypatch.setattr(storage, "check_buckets", unreachable)
    app.state.reaper.cancel()
    working._loops[0].cancel()
    await asyncio.sleep(0.05)
    r = await client.get("/ready")
    checks = r.json()["checks"]
    assert r.status_code == 503 and r.json()["status"] == "not ready"
    assert checks["storage"] == "ConnectionError"  # the type only: no connection string
    assert checks["reaper"] == "stopped" and checks["dispatcher"] == "stopped lanes: export"
    assert checks["database"] == "ok" and "secret" not in r.text


async def test_a_slow_database_is_not_ready(client, working, monkeypatch):
    async def hang() -> None:
        await asyncio.sleep(10)

    monkeypatch.setattr(health_routes, "_database", hang)
    monkeypatch.setattr(health_routes, "DATABASE_TIMEOUT_SECONDS", 0.05)
    r = await client.get("/ready")
    assert r.status_code == 503 and r.json()["checks"]["database"].startswith("no answer")


async def test_before_the_jobs_start_it_is_not_ready_but_it_is_alive(client, monkeypatch):
    monkeypatch.setattr(storage, "check_buckets", lambda timeout: None)
    set_dispatcher(None)
    r = await client.get("/ready")
    assert r.status_code == 503 and r.json()["checks"]["dispatcher"] == "not started"
    assert (await client.get("/health")).json() == {"status": "healthy"}
