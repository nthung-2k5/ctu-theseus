"""E3c (RQ3): after a crash, is anything left stuck, resumed by mistake, or overwritten by a late result?

A crash is simulated the way it looks from the database: rows in every in-flight state with nobody working on
them. Then the platform's own startup recovery (`jobs.recovery.recover_on_startup`) runs, and afterwards every
recovered run receives the events its dead worker "would have sent" (a metric and a `succeeded` status), as a
thread that outlived a cancel or a slow remote worker really can.

Measured against the stated policy:
  * local runs that were training -> failed, never resumed       * queued runs -> untouched
  * runs on a remote worker -> untouched (the worker is still alive)
  * exports mid-flight -> re-queued if attempts remain, else failed
  * model validations mid-flight -> re-queued if attempts remain, else failed
  * snapshots mid-build -> failed
  * rows still in an in-flight state with no owner afterwards: 0
  * terminal runs changed by a late event: 0
"""

import uuid
from typing import Any

import sqlalchemy as sa

from _common import drop_database, fresh_database, run, save, seed_project

N = {
    "runs_running_local": 30,
    "runs_queued": 10,
    "runs_running_remote": 10,
    "exports_with_attempts_left": 20,
    "exports_exhausted": 10,
    "models_with_attempts_left": 6,
    "models_exhausted": 4,
    "snapshots_building": 10,
}


async def seed(sm: Any) -> dict[str, list[uuid.UUID]]:
    from omnitrain.db.models import CustomModel, DatasetVersion, ModelExport, TrainingRun, TrainingWorker

    ids: dict[str, list[uuid.UUID]] = {k: [] for k in N}
    async with sm() as s:
        base = await seed_project(s)
        worker = TrainingWorker(name="gpu-box", token_hash="0" * 64)
        s.add(worker)
        await s.flush()

        def a_run(status: str, **kw: Any) -> TrainingRun:
            r = TrainingRun(
                name="run", project_id=base["project_id"], dataset_version_id=base["version_id"],
                hyperparameters={}, status=status, **kw,
            )  # fmt: skip
            s.add(r)
            return r

        local = [a_run("running", claimed_by="old-host:1", attempt=1) for _ in range(N["runs_running_local"])]
        queued = [a_run("queued") for _ in range(N["runs_queued"])]
        remote = [
            a_run("running", worker_id=worker.id, claimed_by=f"worker:{worker.id}", attempt=1)
            for _ in range(N["runs_running_remote"])
        ]
        done = a_run("succeeded")
        await s.flush()
        ids["runs_running_local"] = [r.id for r in local]
        ids["runs_queued"] = [r.id for r in queued]
        ids["runs_running_remote"] = [r.id for r in remote]

        def an_export(status: str, attempt: int) -> ModelExport:
            e = ModelExport(run_id=done.id, user_id=base["user_id"], format="onnx", status=status, attempt=attempt, max_attempts=3)
            s.add(e)
            return e

        left = [an_export("converting" if i % 2 else "assembling", 1) for i in range(N["exports_with_attempts_left"])]
        spent = [an_export("converting" if i % 2 else "assembling", 3) for i in range(N["exports_exhausted"])]

        def a_model(attempt: int) -> CustomModel:
            m = CustomModel(
                backend="pytorch", kind="hf_image", name="m", source_kind="hub", source_ref="org/model",
                status="validating", attempt=attempt, max_attempts=3,
            )  # fmt: skip
            s.add(m)
            return m

        m_left = [a_model(1) for _ in range(N["models_with_attempts_left"])]
        m_spent = [a_model(3) for _ in range(N["models_exhausted"])]
        snaps = [
            DatasetVersion(dataset_id=base["project_id"], version_tag=f"building-{i}", status="building")
            for i in range(N["snapshots_building"])
        ]
        s.add_all(snaps)
        await s.commit()
        ids["exports_with_attempts_left"] = [e.id for e in left]
        ids["exports_exhausted"] = [e.id for e in spent]
        ids["models_with_attempts_left"] = [m.id for m in m_left]
        ids["models_exhausted"] = [m.id for m in m_spent]
        ids["snapshots_building"] = [v.id for v in snaps]
    return ids


async def statuses(sm: Any, model: Any, ids: list[uuid.UUID]) -> dict[str, int]:
    async with sm() as s:
        rows = (
            await s.execute(sa.select(model.status, sa.func.count()).where(model.id.in_(ids)).group_by(model.status))
        ).all()
    return {str(status): n for status, n in rows}


async def main() -> None:
    from omnitrain.db.models import CustomModel, DatasetVersion, ModelExport, RunEvent, TrainingRun
    from omnitrain.events import InProcessRunEventBus, set_event_bus, set_event_writer
    from omnitrain.events.writer import EventWriter
    from omnitrain.jobs.recovery import recover_on_startup

    sm = await fresh_database()
    try:
        ids = await seed(sm)
        bus = InProcessRunEventBus()
        set_event_bus(bus)
        writer = EventWriter(bus)
        await writer.start()
        set_event_writer(writer)

        report = await recover_on_startup()

        after = {
            "runs_running_local": await statuses(sm, TrainingRun, ids["runs_running_local"]),
            "runs_queued": await statuses(sm, TrainingRun, ids["runs_queued"]),
            "runs_running_remote": await statuses(sm, TrainingRun, ids["runs_running_remote"]),
            "exports_with_attempts_left": await statuses(sm, ModelExport, ids["exports_with_attempts_left"]),
            "exports_exhausted": await statuses(sm, ModelExport, ids["exports_exhausted"]),
            "models_with_attempts_left": await statuses(sm, CustomModel, ids["models_with_attempts_left"]),
            "models_exhausted": await statuses(sm, CustomModel, ids["models_exhausted"]),
            "snapshots_building": await statuses(sm, DatasetVersion, ids["snapshots_building"]),
        }
        expected = {
            "runs_running_local": {"failed": N["runs_running_local"]},
            "runs_queued": {"queued": N["runs_queued"]},
            "runs_running_remote": {"running": N["runs_running_remote"]},
            "exports_with_attempts_left": {"pending": N["exports_with_attempts_left"]},
            "exports_exhausted": {"failed": N["exports_exhausted"]},
            "models_with_attempts_left": {"uploaded": N["models_with_attempts_left"]},
            "models_exhausted": {"failed": N["models_exhausted"]},
            "snapshots_building": {"failed": N["snapshots_building"]},
        }

        # Orphans: in-flight rows that nobody owns after recovery (a remote run still has its worker).
        async with sm() as s:
            orphans = (
                await s.execute(
                    sa.text(
                        "SELECT (SELECT count(*) FROM training_runs WHERE status = 'running' AND worker_id IS NULL)"
                        " + (SELECT count(*) FROM exports WHERE status IN ('converting', 'assembling'))"
                        " + (SELECT count(*) FROM custom_models WHERE status = 'validating')"
                        " + (SELECT count(*) FROM dataset_versions WHERE status = 'building')"
                    )
                )
            ).scalar_one()
            events_before = (await s.execute(sa.select(sa.func.count()).select_from(RunEvent))).scalar_one()

        # Late results from the workers that died: none may change a run that recovery already ended.
        failed_runs = ids["runs_running_local"]
        for rid in failed_runs:
            writer.metric(rid, 7, "validation", {"loss": 0.01})
            writer.status(rid, "succeeded")
        await writer.flush()
        late = await statuses(sm, TrainingRun, failed_runs)
        async with sm() as s:
            events_after = (await s.execute(sa.select(sa.func.count()).select_from(RunEvent))).scalar_one()
            metrics_written = (
                await s.execute(sa.text("SELECT count(*) FROM training_metrics WHERE training_run_id = ANY(:ids)"), {"ids": failed_runs})
            ).scalar_one()
        await writer.stop()
        set_event_writer(None)

        rows = [
            {"group": k, "seeded": N[k], "expected": expected[k], "observed": after[k], "asExpected": after[k] == expected[k]}
            for k in N
        ]
        save(
            "e3c_recovery",
            {
                "rows": rows,
                "allAsExpected": all(r["asExpected"] for r in rows),
                "orphansAfterRecovery": orphans,
                "lateEventsSent": 2 * len(failed_runs),
                "runsChangedByLateEvents": len(failed_runs) - late.get("failed", 0),
                "eventsRecordedForLateEvents": events_after - events_before,
                "metricsWrittenForLateEvents": metrics_written,
                "recoveryReport": {k: getattr(report, k) for k in vars(report)},
            },
        )
        for r in rows:
            print(f"  {r['group']:28s} seeded {r['seeded']:3d}  observed {r['observed']}  {'OK' if r['asExpected'] else 'MISMATCH'}")
        print(f"  orphans {orphans}; runs changed by late events {len(failed_runs) - late.get('failed', 0)}; late events recorded {events_after - events_before}")
    finally:
        await drop_database()


if __name__ == "__main__":
    run(main())
