"""Training runs: list / start / cancel / delete, live events (SSE) and evaluation."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from omnitrain.api.deps import ProjectDep, RunDep, SessionDep
from omnitrain.core import constants as C
from omnitrain.db.models import (
    CustomModel,
    Dataset,
    DatasetItem,
    DatasetVersion,
    LabelClass,
    Project,
    RunEvaluation,
    TextFeatures,
    TrainingMetric,
    TrainingRun,
    TrainingWorker,
)
from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.events import get_event_bus, get_event_writer
from omnitrain.events.stream import stream_run_events
from omnitrain.jobs import abort
from omnitrain.plugins.backends.registry import (
    describe,
    find_backend,
    list_backends,
    model_param_name,
    trainable_backends,
)
from omnitrain.schemas.training import (
    ErrorItem,
    EvaluationErrorRow,
    EvaluationErrorsResponse,
    EvaluationOut,
    EvaluationResponse,
    MetricRow,
    ModelChoiceOut,
    RunCreatedResponse,
    RunDetail,
    RunDetailResponse,
    RunListResponse,
    RunRow,
    RunStatusResponse,
    RunSummary,
    RunVersion,
    RunVersionDataset,
    TrainBody,
    TrainingBackendListResponse,
    TrainingBackendOut,
)
from omnitrain.services import model_catalog, storage
from omnitrain.services.cleanup import cleanup_run_storage
from omnitrain.services.evaluation_score import evaluation_brief
from omnitrain.services.training import QueueError, queue_training

router = APIRouter(tags=["training"])

ERRORS_PER_PAGE = 50


def _backend_out(info) -> TrainingBackendOut:
    return TrainingBackendOut(
        id=info.id,
        label=info.label,
        description=info.description,
        available=info.available,
        unavailable_reason=info.unavailable_reason,
        supported_tasks=info.supported_tasks,
        models=[ModelChoiceOut(**m.model_dump()) for m in info.models],
        model_param_name=info.model_param_name,
        params=info.params,
    )


@router.get("/training-backends", response_model=TrainingBackendListResponse)
async def list_training_backends() -> TrainingBackendListResponse:
    """Every installed trainer backend, whether or not it is currently available (e.g. a missing
    optional dependency) — for a global settings/diagnostics view, not task-scoped model choice."""
    return TrainingBackendListResponse(backends=[_backend_out(describe(b)) for b in list_backends()])


@router.get("/projects/{project_id}/training-backends", response_model=TrainingBackendListResponse)
async def list_project_training_backends(project: ProjectDep, session: SessionDep) -> TrainingBackendListResponse:
    """Backends that can train this project's task, with their models and hyperparameters — what
    the create-run / create-sweep panel renders. Only available, enabled backends are included.

    A backend's models are its built-ins (minus what an admin switched off) plus the custom models the
    project's owner may use: their own private ones and the global ones an admin made available."""
    task = get_task_descriptor(project.task)
    backends = []
    # trainable_backends leaves out a backend an admin switched off for this task, so it is no longer offered.
    for b in trainable_backends(task):
        info = describe(b, task)
        info.models = await model_catalog.list_models(session, project.user_id, task, b)
        backends.append(_backend_out(info))
    return TrainingBackendListResponse(backends=backends)


@router.get("/projects/{project_id}/runs", response_model=RunListResponse)
async def list_runs(project: ProjectDep, session: SessionDep) -> RunListResponse:
    rows = (
        await session.execute(
            sa.select(TrainingRun, RunEvaluation)
            .outerjoin(RunEvaluation, RunEvaluation.run_id == TrainingRun.id)
            .where(TrainingRun.project_id == project.id)
            .order_by(TrainingRun.created_at.desc(), TrainingRun.id.desc())
        )
    ).all()
    runs = []
    for run, evaluation in rows:
        item = RunSummary.model_validate(run)
        item.evaluation = evaluation_brief(evaluation)
        runs.append(item)
    return RunListResponse(runs=runs)


async def _model_label(session: SessionDep, run: TrainingRun) -> str | None:
    """What to call the model a run used: a custom model's name, else the built-in's label."""
    if run.custom_model_id is not None:
        custom = await session.get(CustomModel, run.custom_model_id)
        return custom.name if custom is not None else None
    backend = find_backend(run.backend)
    model_id = (run.hyperparameters or {}).get(model_param_name(backend)) if backend is not None else None
    if backend is None or not model_id:
        return None
    project = await session.get(Project, run.project_id)
    known = {m.id: m.label for m in backend.models(get_task_descriptor(project.task))}
    return known.get(model_id, model_id)


async def _worker_name(session: SessionDep, run: TrainingRun) -> str | None:
    if run.worker_id is None:
        return None
    worker = await session.get(TrainingWorker, run.worker_id)
    return worker.name if worker is not None else None


@router.get("/runs/{run_id}", response_model=RunDetailResponse)
async def get_run(run: RunDep, session: SessionDep) -> RunDetailResponse:
    version = await session.get(DatasetVersion, run.dataset_version_id)
    dataset = await session.get(Dataset, version.dataset_id)
    metrics = (
        (
            await session.execute(
                sa.select(TrainingMetric)
                .where(TrainingMetric.training_run_id == run.id)
                .order_by(TrainingMetric.epoch, TrainingMetric.split, TrainingMetric.metric_name)
            )
        )
        .scalars()
        .all()
    )
    detail = RunDetail(
        id=run.id,
        name=run.name,
        status=run.status,
        backend=run.backend,
        hyperparameters=run.hyperparameters,
        custom_model_id=run.custom_model_id,
        model_label=await _model_label(session, run),
        worker_name=await _worker_name(session, run),
        failed_message=run.failed_message,
        started_at=run.started_at,
        completed_at=run.completed_at,
        created_at=run.created_at,
        dataset_version=RunVersion(
            **{c: getattr(version, c) for c in RunVersion.model_fields if c not in ("dataset", "preprocessing_ops")},
            dataset=RunVersionDataset(project_id=version.dataset_id, modality=dataset.modality),
            preprocessing_ops=_preprocessing_op_ids(version.preprocessing_config),
        ),
        metrics=[MetricRow.model_validate(m) for m in metrics],
    )
    return RunDetailResponse(run=detail)


def _preprocessing_op_ids(config: Any) -> list[str]:
    """The op ids of a stored PreprocessingConfig, in order and without repeats; [] for a snapshot without one."""
    ops = config.get("ops") if isinstance(config, dict) else None
    ids = [op["id"] for op in ops or [] if isinstance(op, dict) and isinstance(op.get("id"), str)]
    return list(dict.fromkeys(ids))


@router.post("/projects/{project_id}/train", response_model=RunCreatedResponse)
async def start_training(body: TrainBody, project: ProjectDep, session: SessionDep) -> RunCreatedResponse:
    version = await session.get(DatasetVersion, body.dataset_version_id)
    if version is None:
        raise HTTPException(404, "Dataset version not found")
    if version.dataset_id != project.id:
        raise HTTPException(400, "Dataset version does not belong to this project")

    result = await queue_training(
        session,
        project_id=project.id,
        name=body.name,
        task=project.task,
        dataset_version_id=body.dataset_version_id,
        backend_id=body.backend,
        hyperparameters=body.hyperparameters,
    )
    if isinstance(result, QueueError):
        raise HTTPException(result.code, result.message)
    return RunCreatedResponse(run=RunRow.model_validate(result))


@router.post("/runs/{run_id}/cancel", status_code=204)
async def cancel_run(run: RunDep) -> None:
    # Only an in-flight run can be canceled. Without this, cancelling a succeeded run flipped it to
    # `canceled`, which permanently blocks inference and export for a model that trained fine.
    if run.status not in ("queued", "running"):
        raise HTTPException(409, f"Cannot cancel a run with status '{run.status}': it has already finished")
    if not await abort.request_cancel(run.id):
        raise HTTPException(409, "Cannot cancel a run that has already finished")


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(run: RunDep, session: SessionDep) -> None:
    """Delete a run whatever its status. An in-flight run is stopped first."""
    if run.status in ("queued", "running"):
        await abort.request_cancel(run.id)
        await get_event_writer().flush()  # so no late event targets the row deleted below
    await cleanup_run_storage(run.id)
    await session.delete(run)
    await session.commit()


@router.get("/runs/{run_id}/status", response_model=RunStatusResponse)
async def get_run_status(run: RunDep, session: SessionDep) -> RunStatusResponse:
    """Short-poll fallback for the live console."""
    latest = (
        await session.execute(
            sa.select(sa.func.max(TrainingMetric.epoch)).where(TrainingMetric.training_run_id == run.id)
        )
    ).scalar_one()
    metrics = []
    if latest is not None:
        metrics = (
            (
                await session.execute(
                    sa.select(TrainingMetric).where(
                        TrainingMetric.training_run_id == run.id, TrainingMetric.epoch == latest
                    )
                )
            )
            .scalars()
            .all()
        )
    hp = run.hyperparameters if isinstance(run.hyperparameters, dict) else {}
    schedule = hp.get("schedule") if isinstance(hp.get("schedule"), dict) else {}
    epochs_total = hp.get("epochs") or schedule.get("epochs")
    return RunStatusResponse(
        status=run.status,
        epochs_total=epochs_total,
        latest_metrics=[MetricRow.model_validate(m) for m in metrics],
    )


# -- Live events (SSE) -----------------------------------------------------------------------


def _sse(event: dict) -> str:
    return f"id: {event['seq']}\nevent: {event['kind']}\ndata: {json.dumps(event['payload'])}\n\n"


@router.get("/runs/{run_id}/events", include_in_schema=False)
async def stream_events(
    run: RunDep,
    session: SessionDep,
    request: Request,
    last_event_id: Annotated[str | None, Query(alias="lastEventId")] = None,
) -> StreamingResponse:
    """status / metric events, replayable through the standard Last-Event-ID reconnect header, or `lastEventId`
    for a client opening a new EventSource, which cannot set a header. The header wins.

    The SSE id is the run_events.seq. Documented here rather than in OpenAPI: browsers consume it
    with a native EventSource, which no generated client can model.
    """
    run_id = run.id
    last = request.headers.get("last-event-id") or last_event_id or ""
    after_seq = int(last) if last.isdigit() else 0
    # This stream can live for hours. Release the pooled connection NOW: the ownership check left
    # the request session in a transaction, and holding it would exhaust the pool after a handful
    # of open consoles.
    await session.close()

    async def body() -> AsyncIterator[str]:
        yield "retry: 3000\n\n"
        async for event in stream_run_events(get_event_bus(), run_id, after_seq):
            yield ": keepalive\n\n" if event is None else _sse(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# -- Evaluation ---------------------------------------------------------------------


@router.get("/runs/{run_id}/evaluation", response_model=EvaluationResponse)
async def get_run_evaluation(run: RunDep, session: SessionDep) -> EvaluationResponse:
    evaluation = await session.get(RunEvaluation, run.id)
    if evaluation is None:
        raise HTTPException(404, "No evaluation report for this run yet")
    return EvaluationResponse(evaluation=EvaluationOut.model_validate(evaluation))


@router.get("/runs/{run_id}/evaluation/errors", response_model=EvaluationErrorsResponse)
async def get_run_evaluation_errors(
    run: RunDep,
    session: SessionDep,
    page: Annotated[int, Query(ge=1)] = 1,
    class_id: Annotated[uuid.UUID | None, Query(alias="classId")] = None,
) -> EvaluationErrorsResponse:
    """Paginated misclassified rows from the report, joined back to their pool items."""
    evaluation = await session.get(RunEvaluation, run.id)
    if evaluation is None or evaluation.status != "success" or not evaluation.report:
        raise HTTPException(404, "No evaluation report for this run yet")

    errors = list((evaluation.report or {}).get("topErrors") or [])
    if class_id is not None:
        # topErrors stores the model's own label STRINGS, never a Postgres class id
        # (label_classes has no idea which index a run assigned to which class), so resolve the
        # class to its name first.
        cls = await session.get(LabelClass, class_id)
        if cls is None:
            raise HTTPException(400, "Unknown label class")
        errors = [e for e in errors if e.get("actual") == cls.name]

    total = len(errors)
    page_errors = errors[(page - 1) * ERRORS_PER_PAGE : page * ERRORS_PER_PAGE]
    item_ids = [uuid.UUID(e["itemId"]) for e in page_errors]
    items: dict[uuid.UUID, tuple[DatasetItem, str | None]] = {}
    if item_ids:
        rows = (
            await session.execute(
                sa.select(DatasetItem, TextFeatures.raw_text)
                .outerjoin(TextFeatures, TextFeatures.item_id == DatasetItem.id)
                .where(DatasetItem.id.in_(item_ids))
            )
        ).all()
        items = {item.id: (item, text) for item, text in rows}

    out = []
    for e in page_errors:
        found = items.get(uuid.UUID(e["itemId"]))
        item_out = None
        if found is not None:
            item, text = found
            url = storage.get_download_url(C.BUCKET_DATASETS, item.storage_url) if item.storage_url else None
            item_out = ErrorItem(id=item.id, text=text, download_url=url)
        out.append(
            EvaluationErrorRow(
                item_id=e["itemId"],
                actual=e["actual"],
                predicted=e["predicted"],
                confidence=e.get("confidence"),
                item=item_out,
            )
        )
    return EvaluationErrorsResponse(errors=out, total=total, page=page, per_page=ERRORS_PER_PAGE)
