"""Startup recovery: settle every job a previous process left in flight.

Runs after the event writer starts and BEFORE the dispatchers do, so nothing new is claimed
until the old state is reconciled. With exactly one process, a restart is unambiguous: whatever
is marked in-flight in the database is definitely not running any more.

  training   running -> failed. NEVER auto-resumed: that is what max_deliver=1 meant. A restarted
             run must not silently re-burn hours of GPU. Queued runs are untouched (they never
             started, so they are simply picked up). Only runs this server was training: a run on a
             remote worker (worker_id set) keeps going through a restart, and the heartbeat reaper
             fails it if the worker really died.
  export     converting/assembling -> pending (assembly rewrites the same S3 keys, so re-running
             is idempotent), or failed once attempts are exhausted.
  snapshot   building -> failed (the parquet build is in-process and cannot resume).
  custom model  validating -> uploaded (validation is idempotent: it re-downloads and re-checks), or failed
             once attempts are exhausted.
  dataset export  assembling -> pending (it rewrites the same S3 key), or failed once attempts are exhausted.
"""

import logging
from dataclasses import dataclass

import sqlalchemy as sa

from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import CustomModel, DatasetExport, DatasetVersion, ModelExport, TrainingRun
from omnitrain.events import get_event_writer

logger = logging.getLogger(__name__)

RESTART_MESSAGE = "Server restarted during the job"


@dataclass
class RecoveryReport:
    runs_failed: int = 0
    exports_requeued: int = 0
    exports_failed: int = 0
    snapshots_failed: int = 0
    models_requeued: int = 0
    models_failed: int = 0
    dataset_exports_requeued: int = 0
    dataset_exports_failed: int = 0


async def recover_on_startup() -> RecoveryReport:
    report = RecoveryReport()
    sessionmaker = get_sessionmaker()

    # Training: fail through the writer, so the CAS guard applies and an SSE client is told.
    async with sessionmaker() as s:
        run_ids = (
            (
                await s.execute(
                    sa.update(TrainingRun)
                    .where(TrainingRun.status == "running", TrainingRun.worker_id.is_(None))
                    .values(claimed_by=None, lease_expires_at=None, last_error=RESTART_MESSAGE)
                    .returning(TrainingRun.id)
                )
            )
            .scalars()
            .all()
        )
        await s.commit()
    writer = get_event_writer()
    for run_id in run_ids:
        writer.status(run_id, "failed", "Server restarted during training")
    await writer.flush()
    report.runs_failed = len(run_ids)

    async with sessionmaker() as s:
        in_flight = ("converting", "assembling")
        requeued = (
            (
                await s.execute(
                    sa.update(ModelExport)
                    .where(ModelExport.status.in_(in_flight), ModelExport.attempt < ModelExport.max_attempts)
                    .values(
                        status="pending",
                        claimed_by=None,
                        lease_expires_at=None,
                        available_at=sa.func.now(),
                        last_error=RESTART_MESSAGE,
                    )  # fmt: skip
                    .returning(ModelExport.id)
                )
            )
            .scalars()
            .all()
        )
        failed = (
            (
                await s.execute(
                    sa.update(ModelExport)
                    .where(ModelExport.status.in_(in_flight))
                    .values(
                        status="failed",
                        claimed_by=None,
                        lease_expires_at=None,
                        failed_message=RESTART_MESSAGE,
                        last_error=RESTART_MESSAGE,
                    )  # fmt: skip
                    .returning(ModelExport.id)
                )
            )
            .scalars()
            .all()
        )
        report.exports_requeued, report.exports_failed = len(requeued), len(failed)

        snapshots = (
            (
                await s.execute(
                    sa.update(DatasetVersion)
                    .where(DatasetVersion.status == "building")
                    .values(status="failed", failed_message="Server restarted while building the snapshot")
                    .returning(DatasetVersion.id)
                )
            )
            .scalars()
            .all()
        )
        report.snapshots_failed = len(snapshots)

        requeued_models = (
            (
                await s.execute(
                    sa.update(CustomModel)
                    .where(CustomModel.status == "validating", CustomModel.attempt < CustomModel.max_attempts)
                    .values(
                        status="uploaded",
                        claimed_by=None,
                        lease_expires_at=None,
                        available_at=sa.func.now(),
                        last_error=RESTART_MESSAGE,
                    )  # fmt: skip
                    .returning(CustomModel.id)
                )
            )
            .scalars()
            .all()
        )
        failed_models = (
            (
                await s.execute(
                    sa.update(CustomModel)
                    .where(CustomModel.status == "validating")
                    .values(status="failed", claimed_by=None, lease_expires_at=None, last_error=RESTART_MESSAGE)
                    .returning(CustomModel.id)
                )
            )
            .scalars()
            .all()
        )
        report.models_requeued, report.models_failed = len(requeued_models), len(failed_models)

        requeued_datasets = (
            (
                await s.execute(
                    sa.update(DatasetExport)
                    .where(DatasetExport.status == "assembling", DatasetExport.attempt < DatasetExport.max_attempts)
                    .values(
                        status="pending",
                        claimed_by=None,
                        lease_expires_at=None,
                        available_at=sa.func.now(),
                        last_error=RESTART_MESSAGE,
                    )  # fmt: skip
                    .returning(DatasetExport.id)
                )
            )
            .scalars()
            .all()
        )
        failed_datasets = (
            (
                await s.execute(
                    sa.update(DatasetExport)
                    .where(DatasetExport.status == "assembling")
                    .values(
                        status="failed",
                        claimed_by=None,
                        lease_expires_at=None,
                        failed_message=RESTART_MESSAGE,
                        last_error=RESTART_MESSAGE,
                    )  # fmt: skip
                    .returning(DatasetExport.id)
                )
            )
            .scalars()
            .all()
        )
        report.dataset_exports_requeued = len(requeued_datasets)
        report.dataset_exports_failed = len(failed_datasets)
        await s.commit()

    logger.info("Startup recovery: %s", report)
    return report
