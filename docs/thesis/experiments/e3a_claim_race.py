"""E3a (RQ3): can two workers ever be handed the same job?

M queued training runs, W concurrent claimers, each on its own Postgres connection, each claiming until the queue is
empty. Three ways of claiming are compared on the same data:

  * platform   `jobs.queue.claim_one`: one statement, `UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP LOCKED)`,
               which also checks the status. This is what the dispatcher runs.
  * guarded    read the oldest queued id, then `UPDATE ... WHERE id = :id AND status = 'queued'`. The status column
               is still the lock, but claimers collide on the same row and lose the round trip.
  * naive      read the oldest queued id, then `UPDATE ... WHERE id = :id`. No guard: the textbook mistake.

Measured per trial: jobs handed to more than one claimer, round trips wasted, and wall time.
"""

import asyncio
import time
import uuid
from typing import Any

import sqlalchemy as sa

from _common import drop_database, fresh_database, mean, run, save, seed_project

JOBS = 200
CLAIMERS = 16
TRIALS = 5

PICK = sa.text("SELECT id FROM training_runs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1")
TAKE_NAIVE = sa.text("UPDATE training_runs SET status = 'running', attempt = attempt + 1 WHERE id = :id RETURNING id")
TAKE_GUARDED = sa.text(
    "UPDATE training_runs SET status = 'running', attempt = attempt + 1 "
    "WHERE id = :id AND status = 'queued' RETURNING id"
)


async def seed(sm: Any) -> None:
    from omnitrain.db.models import TrainingRun

    async with sm() as s:
        await s.execute(sa.text("TRUNCATE users RESTART IDENTITY CASCADE"))
        ids = await seed_project(s)
        for i in range(JOBS):
            s.add(
                TrainingRun(
                    name=f"run {i}", project_id=ids["project_id"], dataset_version_id=ids["version_id"],
                    hyperparameters={}, status="queued",
                )
            )  # fmt: skip
        await s.commit()


async def claimer_platform(sm: Any, name: str, log: list[Any], stats: dict[str, int]) -> None:
    from omnitrain.jobs import queue

    while True:
        stats["round_trips"] += 1
        job = await queue.claim_one(queue.TRAIN, name, 300)
        if job is None:
            return
        log.append((job, name))


async def claimer_two_step(sm: Any, name: str, log: list[Any], stats: dict[str, int], take: Any) -> None:
    while True:
        async with sm() as s:
            job = (await s.execute(PICK)).scalar_one_or_none()
            await s.commit()
        if job is None:
            return
        await asyncio.sleep(0)  # the application does something between reading and writing
        async with sm() as s:
            stats["round_trips"] += 1
            won = (await s.execute(take, {"id": job})).first()
            await s.commit()
        if won is None:
            stats["wasted"] += 1
            continue
        log.append((job, name))


async def trial(sm: Any, strategy: str) -> dict[str, Any]:
    await seed(sm)
    log: list[tuple[uuid.UUID, str]] = []
    stats = {"round_trips": 0, "wasted": 0}
    started = time.perf_counter()
    if strategy == "platform":
        tasks = [claimer_platform(sm, f"w{i}", log, stats) for i in range(CLAIMERS)]
    else:
        take = TAKE_NAIVE if strategy == "naive" else TAKE_GUARDED
        tasks = [claimer_two_step(sm, f"w{i}", log, stats, take) for i in range(CLAIMERS)]
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - started
    per_job: dict[uuid.UUID, int] = {}
    for job, _ in log:
        per_job[job] = per_job.get(job, 0) + 1
    async with sm() as s:
        still_queued = (await s.execute(sa.text("SELECT count(*) FROM training_runs WHERE status = 'queued'"))).scalar_one()
    return {
        "claims": len(log),
        "distinctJobs": len(per_job),
        "doubleClaimedJobs": sum(1 for n in per_job.values() if n > 1),
        "extraClaims": len(log) - len(per_job),
        "wastedRoundTrips": stats["wasted"],
        "roundTrips": stats["round_trips"],
        "leftQueued": still_queued,
        "seconds": elapsed,
    }


async def main() -> None:
    sm = await fresh_database()
    out = []
    try:
        for strategy in ("platform", "guarded", "naive"):
            trials = [await trial(sm, strategy) for _ in range(TRIALS)]
            row = {
                "strategy": strategy,
                "trials": TRIALS,
                "jobs": JOBS,
                "claimers": CLAIMERS,
                "meanDoubleClaimedJobs": mean([t["doubleClaimedJobs"] for t in trials]),
                "maxDoubleClaimedJobs": max(t["doubleClaimedJobs"] for t in trials),
                "meanExtraClaims": mean([t["extraClaims"] for t in trials]),
                "meanWastedRoundTrips": mean([t["wastedRoundTrips"] for t in trials]),
                "meanRoundTrips": mean([t["roundTrips"] for t in trials]),
                "allJobsClaimed": all(t["distinctJobs"] == JOBS and t["leftQueued"] == 0 for t in trials),
                "meanSeconds": mean([t["seconds"] for t in trials]),
                "perTrial": trials,
            }
            out.append(row)
            print(
                f"  {strategy:9s} double-claimed jobs {row['meanDoubleClaimedJobs']:6.1f} (max {row['maxDoubleClaimedJobs']})  "
                f"wasted {row['meanWastedRoundTrips']:7.1f}  round trips {row['meanRoundTrips']:7.1f}  {row['meanSeconds']:.2f}s"
            )
    finally:
        await drop_database()
    save("e3a_claim_race", {"rows": out, "jobs": JOBS, "claimers": CLAIMERS, "trials": TRIALS})


if __name__ == "__main__":
    run(main())
