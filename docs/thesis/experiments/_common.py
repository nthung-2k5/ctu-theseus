"""Shared plumbing for the thesis experiments (Chapter 7, part B).

Every experiment is a plain script that calls the platform's own code (the `omnitrain` package under `server/`) and
writes one JSON file to `experiments/results/`. `tools/collect_experiments.py` turns those files into the Typst data
the chapter reads, so no number in the thesis is typed by hand.

Run them with the server's interpreter, from anywhere:

    server/.venv/Scripts/python.exe docs/thesis/experiments/e1_config_effort.py

The database experiments (e3*) need a Postgres 18 server. They use `EXPERIMENT_DATABASE_URI` (default: the test
container on 127.0.0.1:55432) and DROP AND RECREATE the database named there, so never point it at real data.
"""

import asyncio
import json
import os
import pathlib
import platform
import sys
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT / "server"))
# The platform refuses its development defaults unless it is told this is development (omnitrain/settings.py).
os.environ.setdefault("ENVIRONMENT", "development")

DEFAULT_DB = "postgres://theseus:theseus@127.0.0.1:55432/omnitrain_experiments"


def source_version() -> dict[str, Any]:
    """The commit of the code under test and whether the working tree differed from it (outside `docs/`, which is
    not in the repository), so a result can be tied to the code that produced it."""
    import subprocess

    def git(*args: str) -> str:
        # Only the end is trimmed: `status --porcelain` starts a line with a space for an unstaged change, and
        # trimming the front would shift the first line so that a change under docs/ no longer looked like one.
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.rstrip()

    import hashlib

    # The experiment scripts themselves: a digest of every .py file of this folder, so a result also names the
    # version of the script that produced it, whether or not the folder is committed.
    digest = hashlib.sha256()
    for path in sorted(HERE.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    scripts = digest.hexdigest()[:16]
    try:
        dirty = [ln for ln in git("status", "--porcelain").splitlines() if not ln[3:].startswith("docs/")]
        return {"commit": git("rev-parse", "--short", "HEAD"), "workingTreeClean": not dirty, "scriptsSha256": scripts}
    except Exception:  # not a checkout (an exported archive): say so rather than guess
        return {"commit": None, "workingTreeClean": None, "scriptsSha256": scripts}


def save(name: str, data: dict[str, Any]) -> None:
    """Write `results/<name>.json` with provenance (time, interpreter, platform, code commit), and echo a summary."""
    RESULTS.mkdir(exist_ok=True)
    data = {
        "experiment": name,
        "ranAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source": source_version(),
        **data,
    }
    (RESULTS / f"{name}.json").write_bytes(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
    print(f"[{name}] wrote {RESULTS / (name + '.json')}")


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def ci95(xs: list[float]) -> float:
    """Half-width of a normal-approximation 95 % confidence interval of the mean."""
    return 1.96 * stdev(xs) / (len(xs) ** 0.5) if len(xs) > 1 else 0.0


# -- Database ------------------------------------------------------------------------------------------


def database_uri() -> str:
    return os.environ.get("EXPERIMENT_DATABASE_URI", DEFAULT_DB)


async def fresh_database(pool_size: int = 40) -> Any:
    """Drop and recreate the experiment database, create the schema from the models, and wire it into
    `omnitrain.db.base` so the platform's own code (queue, event writer, recovery) runs against it.

    Returns the sessionmaker. The pool is larger than the number of concurrent actors, so each of them holds its own
    connection and they really contend inside Postgres instead of queueing for a shared one.
    """
    import asyncpg
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    import omnitrain.db.models  # noqa: F401
    from omnitrain.db import base

    uri = database_uri()
    parsed = urlparse(uri)
    name = parsed.path.lstrip("/")
    if "experiment" not in name:
        raise SystemExit(f"Refusing to drop a database not named like an experiment database: {name!r}")
    admin = urlunparse(parsed._replace(path="/postgres"))
    conn = await asyncpg.connect(admin, timeout=5)
    try:
        await conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await conn.execute(f'CREATE DATABASE "{name}"')
    finally:
        await conn.close()

    url = "postgresql+asyncpg://" + uri.split("://", 1)[1]
    setup = create_async_engine(url, poolclass=NullPool)
    async with setup.begin() as c:
        await c.run_sync(base.Base.metadata.create_all)
    await setup.dispose()
    # A pool big enough that every concurrent actor holds its own connection, as in the running service.
    engine = create_async_engine(url, pool_size=pool_size, max_overflow=0)
    base._engine = engine
    base._sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    return base._sessionmaker


async def connect_database(pool_size: int = 10) -> Any:
    """Wire an EXISTING experiment database into `omnitrain.db.base` (a second process joining the first one's)."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import omnitrain.db.models  # noqa: F401
    from omnitrain.db import base

    url = "postgresql+asyncpg://" + database_uri().split("://", 1)[1]
    engine = create_async_engine(url, pool_size=pool_size, max_overflow=0)
    base._engine = engine
    base._sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    return base._sessionmaker


async def drop_database() -> None:
    import asyncpg

    from omnitrain.db import base

    if base._engine is not None:
        await base._engine.dispose()
    parsed = urlparse(database_uri())
    conn = await asyncpg.connect(urlunparse(parsed._replace(path="/postgres")), timeout=5)
    try:
        await conn.execute(f'DROP DATABASE IF EXISTS "{parsed.path.lstrip("/")}" WITH (FORCE)')
    finally:
        await conn.close()


async def seed_project(session: Any, task: str = "text_classification", modality: str = "text") -> dict[str, Any]:
    """The minimum rows a training run hangs off: a user, a project, its dataset and one ready snapshot."""
    from omnitrain.db.models import Dataset, DatasetVersion, Project, User

    user = User(name="exp", email=f"exp-{time.time_ns()}@example.com", password_hash="x")
    session.add(user)
    await session.flush()
    project = Project(user_id=user.id, name="exp", task=task)
    session.add(project)
    await session.flush()
    session.add(Dataset(project_id=project.id, modality=modality))
    await session.flush()
    version = DatasetVersion(dataset_id=project.id, version_tag="v1", status="ready")
    session.add(version)
    await session.flush()
    return {"user_id": user.id, "project_id": project.id, "version_id": version.id}


def run(coro: Any) -> Any:
    return asyncio.run(coro)
