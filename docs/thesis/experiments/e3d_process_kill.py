"""E3d (RQ3): what does a real process death leave behind?

E3c checks the recovery policy against rows the experiment wrote itself. This one kills a real process. A child
process runs the platform's `EventWriter` and emits metric events the way a training thread would, recording how
many it handed over; the parent kills it with no warning after a random 1-3 seconds (`Popen.kill`: SIGKILL on Unix,
TerminateProcess on Windows, so nothing in the child gets to flush or clean up), then looks at the database:

  * how many events had been handed to the writer but never committed (the writer batches for up to 50 ms and keeps
    its backlog in an in-memory queue)
  * whether what WAS committed is exactly the first events in order, with no hole in the middle
  * what the platform's own startup recovery (`recover_on_startup`) does to the run the child was training

Two emission rates are used. "steady" is far above what training produces (a few metric events per epoch) and below
what the writer commits, so the loss is bounded by the batch window. "burst" is above the writer's throughput, so a
backlog builds in the queue and a crash loses all of it: the queue is unbounded and not durable. The experiment
bounds what a crash costs; it does not show the cost is zero. No model is trained.
"""

import asyncio
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any

import sqlalchemy as sa
from _common import connect_database, drop_database, fresh_database, mean, run, save, seed_project

TRIALS = 5  # per rate
RATES = {"steady": 0.005, "burst": 0.0005}  # seconds between emitted events


async def child(run_id: str, counter_path: str, interval: float) -> None:
    from omnitrain.events import InProcessRunEventBus, set_event_bus, set_event_writer
    from omnitrain.events.writer import EventWriter

    await connect_database()
    bus = InProcessRunEventBus()
    set_event_bus(bus)
    writer = EventWriter(bus)
    await writer.start()
    set_event_writer(writer)
    rid = uuid.UUID(run_id)
    fd = os.open(counter_path, os.O_WRONLY | os.O_CREAT)

    def emit_forever() -> None:
        """A real thread, as a training thread is, paced against a schedule: on Windows the event loop's clock
        resolution is about 15 ms, so asyncio.sleep(0.005) can return at once and the rate would not be the one asked."""
        start = time.perf_counter()
        i = 0
        while True:
            writer.metric(rid, i, "train", {"loss": 1.0 / (i + 1)})
            i += 1
            os.lseek(fd, 0, 0)
            os.write(fd, f"{i:012d}".encode())
            while time.perf_counter() < start + i * interval:
                time.sleep(0.0002)

    threading.Thread(target=emit_forever, daemon=True).start()
    await asyncio.sleep(3600)  # until the parent kills this process


async def new_run(sm: Any) -> uuid.UUID:
    from omnitrain.db.models import TrainingRun

    async with sm() as s:
        await s.execute(sa.text("TRUNCATE users RESTART IDENTITY CASCADE"))
        ids = await seed_project(s)
        r = TrainingRun(
            name="run", project_id=ids["project_id"], dataset_version_id=ids["version_id"],
            hyperparameters={}, status="running", claimed_by="local",
        )  # fmt: skip
        s.add(r)
        await s.commit()
        return r.id


def read_counter(path: str) -> int:
    try:
        text = open(path, encoding="ascii").read().strip()
        return int(text) if text else 0
    except (OSError, ValueError):
        return 0


async def one_trial(sm: Any, rate: str, interval: float, trial: int) -> dict[str, Any]:
    from omnitrain.db.models import TrainingRun
    from omnitrain.events import InProcessRunEventBus, set_event_bus, set_event_writer
    from omnitrain.events.writer import EventWriter
    from omnitrain.jobs.recovery import recover_on_startup

    run_id = await new_run(sm)
    counter = os.path.join(tempfile.mkdtemp(prefix="e3d_"), "count")
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", str(run_id), counter, str(interval)])
    deadline = time.time() + 60
    while read_counter(counter) == 0 and time.time() < deadline:  # wait for the child to be emitting
        await asyncio.sleep(0.05)
    await asyncio.sleep(random.Random(trial).uniform(1.0, 3.0))
    proc.kill()
    proc.wait()
    emitted = read_counter(counter)
    async with sm() as s:
        epochs = [
            int(e)
            for e in (
                await s.execute(
                    sa.text("SELECT payload->>'epoch' FROM run_events WHERE run_id = :r AND kind = 'metric' ORDER BY seq"),
                    {"r": run_id},
                )
            ).scalars()
        ]
    committed = len(epochs)

    bus = InProcessRunEventBus()
    set_event_bus(bus)
    writer = EventWriter(bus)
    await writer.start()
    set_event_writer(writer)
    await recover_on_startup()
    await writer.flush()
    await writer.stop()
    set_event_writer(None)
    async with sm() as s:
        status = (await s.execute(sa.select(TrainingRun.status).where(TrainingRun.id == run_id))).scalar_one()
    return {
        "rate": rate,
        "emitted": emitted,
        "committed": committed,
        "lost": emitted - committed,
        "committedIsPrefix": epochs == list(range(committed)),
        "statusAfterRecovery": str(status),
    }


async def main() -> None:
    sm = await fresh_database()
    rows: list[dict[str, Any]] = []
    try:
        for rate, interval in RATES.items():
            for trial in range(TRIALS):
                t = await one_trial(sm, rate, interval, trial)
                rows.append(t)
                print(
                    f"  {rate:7s} trial {trial}: emitted {t['emitted']:6d} committed {t['committed']:6d} lost {t['lost']:6d} "
                    f"prefix {t['committedIsPrefix']} -> {t['statusAfterRecovery']}"
                )
    finally:
        await drop_database()
    summary = {}
    for rate in RATES:
        mine = [r for r in rows if r["rate"] == rate]
        summary[rate] = {
            "intervalSeconds": RATES[rate],
            "meanEmitted": mean([r["emitted"] for r in mine]),
            "meanLost": mean([r["lost"] for r in mine]),
            "maxLost": max(r["lost"] for r in mine),
            "meanLostSeconds": mean([r["lost"] for r in mine]) * RATES[rate],
        }
    save(
        "e3d_process_kill",
        {
            "trialsPerRate": TRIALS,
            "rows": rows,
            "summary": summary,
            "allCommittedArePrefixes": all(r["committedIsPrefix"] for r in rows),
            "allRunsFailedAfterRecovery": all(r["statusAfterRecovery"] == "failed" for r in rows),
            "batchWindowSeconds": 0.05,
        },
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        run(child(sys.argv[2], sys.argv[3], float(sys.argv[4])))
    else:
        run(main())
