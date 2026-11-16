"""E3b (RQ3): can a reconnecting client miss a training event?

The live stream is resumable: a client remembers the last event number it saw and asks for "everything after it".
That is only lossless if events become visible in the order of their numbers. `run_events.seq` is an identity
column, which is assigned at INSERT, not at COMMIT, so with several writers a higher number can commit first.

Two designs emit the same N events for one run, from K concurrent emitters, while a reader tails the table exactly
the way the SSE endpoint's backlog query does (`seq > last ORDER BY seq`):

  * platform   every emitter hands its event to the single `EventWriter`, which is the only code that inserts
  * baseline   every emitter inserts in its own transaction and commits after a few milliseconds of other work
               (what "just write the event where it happens" gives)

Measured: events the tailing reader never saw, and (for the platform) whether the in-process bus delivered events
in increasing order.
"""

import asyncio
import random
import threading
import time
import uuid
from typing import Any

import sqlalchemy as sa

from _common import drop_database, fresh_database, mean, run, save, seed_project

EVENTS = 2000
EMITTERS = 8
TRIALS = 5
# Designs without the single writer. "baseline" keeps its original name and its 4 ms window; the others show how the
# loss moves with the window (it is a parameter of the workload, not a constant) and what a lock costs instead.
DESIGNS: dict[str, dict[str, Any]] = {
    "baseline_0ms": {"max_delay": 0.0},
    "baseline_1ms": {"max_delay": 0.001},
    "baseline": {"max_delay": 0.004},
    "baseline_16ms": {"max_delay": 0.016},
    "advisory_lock": {"max_delay": 0.004, "locked": True},
}


async def new_run(sm: Any) -> uuid.UUID:
    from omnitrain.db.models import TrainingRun

    async with sm() as s:
        await s.execute(sa.text("TRUNCATE users RESTART IDENTITY CASCADE"))
        ids = await seed_project(s)
        r = TrainingRun(
            name="run", project_id=ids["project_id"], dataset_version_id=ids["version_id"],
            hyperparameters={}, status="running",
        )  # fmt: skip
        s.add(r)
        await s.commit()
        return r.id


async def tail(sm: Any, run_id: uuid.UUID, seen: set[int], stop: asyncio.Event) -> None:
    """The SSE backlog query, repeated: only ever asks for what lies beyond the last number seen."""
    last = 0
    query = sa.text("SELECT seq FROM run_events WHERE run_id = :r AND seq > :last ORDER BY seq")
    while True:
        finishing = stop.is_set()
        async with sm() as s:
            rows = (await s.execute(query, {"r": run_id, "last": last})).scalars().all()
        for seq in rows:
            seen.add(seq)
            last = seq
        if finishing:
            return
        await asyncio.sleep(0.001)


async def all_seqs(sm: Any, run_id: uuid.UUID) -> set[int]:
    async with sm() as s:
        return set((await s.execute(sa.text("SELECT seq FROM run_events WHERE run_id = :r"), {"r": run_id})).scalars())


async def baseline(sm: Any, run_id: uuid.UUID, max_delay: float = 0.004, locked: bool = False) -> None:
    """Every emitter writes its own event in its own transaction.

    `max_delay` is the time between the INSERT (when `seq` is assigned) and the COMMIT (when the row becomes visible):
    the rest of the emitter's transaction. With `locked`, the emitter first takes a transaction-scoped advisory lock,
    so only one INSERT-to-COMMIT window is open at a time and `seq` order equals commit order: the obvious database-side
    alternative to a single writer, which needs no extra process-wide object."""
    insert = sa.text(
        "INSERT INTO run_events (run_id, kind, payload) VALUES (:r, 'metric', CAST(:p AS jsonb)) RETURNING seq"
    )

    async def emitter(k: int) -> None:
        rng = random.Random(k)
        for i in range(EVENTS // EMITTERS):
            async with sm() as s:
                if locked:
                    await s.execute(sa.text("SELECT pg_advisory_xact_lock(424242)"))
                await s.execute(insert, {"r": run_id, "p": f'{{"epoch": {k * 100000 + i}}}'})
                if max_delay:
                    await asyncio.sleep(rng.uniform(0, max_delay))  # the rest of the emitter's transaction
                await s.commit()

    await asyncio.gather(*(emitter(k) for k in range(EMITTERS)))


async def platform(sm: Any, run_id: uuid.UUID, bus_order: dict[str, int]) -> None:
    from omnitrain.events import InProcessRunEventBus, set_event_bus, set_event_writer
    from omnitrain.events.bus import CLOSED
    from omnitrain.events.writer import EventWriter

    bus = InProcessRunEventBus()
    set_event_bus(bus)
    writer = EventWriter(bus)
    await writer.start()
    set_event_writer(writer)
    sub = bus.subscribe(str(run_id))

    async def drain() -> None:
        last = 0
        while True:
            item = await sub.queue.get()
            if item is CLOSED or item is None:
                return
            bus_order["delivered"] += 1
            if item["seq"] <= last:
                bus_order["outOfOrder"] += 1
            last = item["seq"]

    drainer = asyncio.create_task(drain())

    def emitter(k: int) -> None:  # a real thread, as a training thread is
        for i in range(EVENTS // EMITTERS):
            writer.metric(run_id, k * 100000 + i, "train", {"loss": 1.0 / (i + 1)})

    threads = [threading.Thread(target=emitter, args=(k,)) for k in range(EMITTERS)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        await asyncio.sleep(0.01)
    await writer.flush()
    await asyncio.sleep(0.05)
    sub.queue.put_nowait(None)
    await drainer
    await writer.stop()
    set_event_writer(None)


async def trial(sm: Any, design: str) -> dict[str, Any]:
    run_id = await new_run(sm)
    seen: set[int] = set()
    stop = asyncio.Event()
    reader = asyncio.create_task(tail(sm, run_id, seen, stop))
    bus_order = {"delivered": 0, "outOfOrder": 0}
    started = time.perf_counter()
    if design == "platform":
        await platform(sm, run_id, bus_order)
    else:
        await baseline(sm, run_id, **DESIGNS[design])
    elapsed = time.perf_counter() - started
    stop.set()
    await reader
    written = await all_seqs(sm, run_id)
    return {
        "written": len(written),
        "seenByTailReader": len(seen & written),
        "missed": len(written - seen),
        "busDelivered": bus_order["delivered"],
        "busOutOfOrder": bus_order["outOfOrder"],
        "seconds": elapsed,
    }


async def main() -> None:
    sm = await fresh_database()
    rows = []
    try:
        for design in ("platform", *DESIGNS):
            trials = [await trial(sm, design) for _ in range(TRIALS)]
            row = {
                "design": design,
                "trials": TRIALS,
                "events": EVENTS,
                "emitters": EMITTERS,
                "meanWritten": mean([t["written"] for t in trials]),
                "meanMissed": mean([t["missed"] for t in trials]),
                "maxMissed": max(t["missed"] for t in trials),
                "minMissed": min(t["missed"] for t in trials),
                "trialsWithLoss": sum(1 for t in trials if t["missed"] > 0),
                "busDelivered": sum(t["busDelivered"] for t in trials),
                "busOutOfOrder": sum(t["busOutOfOrder"] for t in trials),
                "meanSeconds": mean([t["seconds"] for t in trials]),
                "eventsPerSecond": EVENTS / mean([t["seconds"] for t in trials]),
                "perTrial": trials,
            }
            rows.append(row)
            print(
                f"  {design:9s} written {row['meanWritten']:7.1f}  missed by tail reader {row['meanMissed']:6.1f} "
                f"(min {row['minMissed']}, max {row['maxMissed']}; {row['trialsWithLoss']}/{TRIALS} trials with loss)  "
                f"bus out of order {row['busOutOfOrder']}/{row['busDelivered']}  {row['eventsPerSecond']:7.0f} events/s"
            )
    finally:
        await drop_database()
    save("e3b_event_order", {"rows": rows, "events": EVENTS, "emitters": EMITTERS, "trials": TRIALS})


if __name__ == "__main__":
    run(main())
