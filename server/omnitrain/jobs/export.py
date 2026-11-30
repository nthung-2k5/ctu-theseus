"""Run one export job: convert the model artifact if needed, then assemble the bundle.

Framework-neutral since trainer backends became a plugin system: the actual model conversion and
golden-sample prediction go through the run's own `TrainerBackend`.

Replaces server/tasks/export.py plus the gateway two-phase dance (converting -> event ->
assembling -> in-memory queue). One job now walks the whole status flow on a single row:

    pending -> converting -> assembling -> ready | failed

Conversion is skipped when the artifact already exists (an earlier export of another format built
from the same artifact already produced it). The gateway lazy-reconcile-on-GET recovery is unnecessary: there
is no dropped event to recover from, and a crashed job is re-queued by lease expiry / startup
recovery, which is safe because both conversion and assembly rewrite the same S3 keys.
"""

import json
import logging
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import sqlalchemy as sa

from omnitrain.core import constants as C
from omnitrain.core.executors import export_executor, run_in_executor
from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import ModelExport, Project, TrainingRun
from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.jobs import queue
from omnitrain.plugins.augmentation import media
from omnitrain.plugins.backends.base import LoadedModel, TrainerBackend
from omnitrain.plugins.backends.registry import get_backend
from omnitrain.plugins.export import bundle
from omnitrain.plugins.export.registry import find_export_format
from omnitrain.plugins.preprocessing.pipeline import replay_ops
from omnitrain.plugins.preprocessing.replay import replay_file, replay_record, replay_text
from omnitrain.services import storage
from omnitrain.services.preprocessing import RawInput, raw_sample_input, replay_recipe
from omnitrain.services.run_models import ensure_run_custom_model
from omnitrain.settings import get_settings

logger = logging.getLogger("omnitrain.jobs.export")

# Loading a model puts it on the GPU. Assembly (zipping) runs two at a time, but model conversion
# is serialized: this is the old worker one-task-at-a-time behavior, kept where it matters.
_conversion_lock = threading.Lock()


def _plain(v: Any) -> Any:
    """A pandas/numpy scalar as a plain Python one. json.dumps has no numpy support and would
    otherwise silently stringify it through the default=str fallback instead of writing a number."""
    return v.item() if hasattr(v, "item") else v


def _shape_input_value(input_columns: list[str], sample_row: "pd.Series") -> tuple[str | None, Any]:
    """(inputColumn, inputValue) for expected.json.

    A single input column keeps the original scalar shape (an s3:// URI for file-backed
    modalities, or the inline text/scalar), which bundle assembly turns into sample/input.<ext>.
    A tabular model (more than one input column) becomes a {column: value} record written as
    sample/input.json; the devkit client predict() takes that same dict shape.
    """
    if len(input_columns) == 1:
        return input_columns[0], _plain(sample_row[input_columns[0]])
    return None, {c: _plain(sample_row[c]) for c in input_columns}


@dataclass
class Replay:
    """What a golden sample needs when the run's snapshot was preprocessed: the recipe a client will apply, and the
    sample row as it was before preprocessing, which is what a client is given."""

    recipe: dict[str, Any]
    raw: RawInput
    modality: str


def _replayed_sample(
    replay: Replay, model: LoadedModel, row: "pd.Series", scratch: str
) -> tuple[pd.DataFrame, str | None, Any]:
    """(the one-row frame to score, inputColumn, the RAW inputValue): the raw input taken through the same replay
    a serving request goes through."""
    ops = replay_ops(replay.recipe)
    values = row.to_dict()
    columns = model.input_columns
    column = columns[0] if len(columns) == 1 else None
    if replay.modality in media.FILE_MODALITIES:
        key = replay.raw.storage_url or ""
        data, ext = replay_file(
            ops, replay.modality, storage.download_bytes(C.BUCKET_DATASETS, key), media.file_ext(key)
        )
        path = Path(scratch) / f"golden{ext}"
        path.write_bytes(data)
        values[columns[0]] = str(path)
        raw_value: Any = f"s3://{C.BUCKET_DATASETS}/{key}"
    elif replay.modality == "text":
        values[columns[0]] = replay_text(ops, replay.raw.text or "")
        raw_value = replay.raw.text
    else:
        features = replay.raw.features or {}
        record = {c: features.get(c) for c in columns}
        values.update(replay_record(ops, record))
        raw_value = record[column] if column else record
    return pd.DataFrame([values]), column, raw_value


def _build_golden_sample(
    backend: type[TrainerBackend], model_dir: str, dataset_key: str, replay: Replay | None = None
) -> dict[str, Any] | None:
    """Run one real test-split row through the trained model.

    Returns the input/output pair the devkit verify script checks its own (re-implemented)
    preprocessing against. Returns None rather than raising for environmental problems, since a
    missing snapshot should skip the verification artifact rather than fail the export.
    """
    try:
        model = backend.load(model_dir)
        df = pd.read_parquet(storage.s3fs_path(C.BUCKET_DATASETS, dataset_key))
        rows = df[df[C.SPLIT_COLUMN_NAME] == "test"] if C.SPLIT_COLUMN_NAME in df.columns else df
        if replay is not None:
            # The row whose raw original `replay` carries: a client starts from that, not from the snapshot's
            # preprocessed value.
            rows = df[df[C.ITEM_ID_COLUMN_NAME] == replay.raw.item_id]
        elif len(rows) == 0:
            rows = df
        sample = rows.iloc[[0]]

        with tempfile.TemporaryDirectory() as scratch:
            if replay is None:
                input_column, input_value = _shape_input_value(model.input_columns, sample.iloc[0])
            else:
                sample, input_column, input_value = _replayed_sample(replay, model, sample.iloc[0], scratch)
            predictions = model.predict(sample)
            # threshold=0.0: this is a reference fixture, not a filtered result. The verify script
            # wants the full distribution to compare.
            predicted = model.golden_prediction(predictions, threshold=0.0)
            output = model.to_output(predictions)
        golden: dict[str, Any] = {
            "schemaVersion": 1,
            "inputColumn": input_column,
            "inputValue": input_value,
            "outputColumn": model.output.name,
            "outputType": model.output.kind,
            "predictions": predicted,
        }
        if replay is not None:
            # Marks `inputValue` as raw for this recipe (see bundle._load_golden).
            golden["datasetPreprocessing"] = replay.recipe["recipe"]
        if model.output.kind == "detections":
            # `predictions` stays the flat `{label: value}` dict every client parses (here the best confidence per
            # class); the boxes themselves ride along for the devkits that can check them.
            golden["detections"] = output["detections"]
        if output["kind"] == "tokens":
            # `predictions` is empty (no distribution over classes); the tag of each word is what a client must match.
            golden["tags"] = [t["tag"] for t in output["tokens"]]
        if output["kind"] == "text":
            # Likewise empty: the text the model wrote is what a client must match.
            golden["text"] = output["text"]
        return golden
    except (AttributeError, TypeError, KeyError, IndexError, NameError):
        # A bug in this function, not a data problem: surface it. These are exactly the failures
        # that used to vanish into `return None`, silently disabling every bundle verify script.
        logger.exception("Bug while building the golden sample for export verification")
        raise
    except Exception:
        logger.exception("Failed to build golden sample for export verification, skipping expected.json")
        return None


def _convert(
    run_id: str,
    backend: type[TrainerBackend],
    artifact_id: str,
    dataset_key: str,
    export_id: str,
    replay: Replay | None = None,
) -> None:
    """Sync: download the trained model, export it, upload the artifact and the golden sample."""
    with _conversion_lock:
        model_dir = storage.download_model(run_id)
        workdir = os.path.join(str(get_settings().temp_dir), "exports", export_id)
        os.makedirs(workdir, exist_ok=True)

        model = backend.load(model_dir)
        artifact = backend.artifacts[artifact_id]
        export_path = backend.convert(model, artifact_id, workdir)
        storage.upload_file(C.BUCKET_MODELS, storage.export_key(run_id, artifact.filename), export_path)

        # Best effort, and idempotent (same S3 key), so re-running per artifact is fine.
        golden = _build_golden_sample(backend, model_dir, dataset_key, replay)
        if golden is not None:
            storage.upload_json(C.BUCKET_MODELS, storage.expected_sample_key(run_id), golden)
        storage.cleanup_temp("exports", export_id)


def _golden_is_raw(run_id: str, recipe: str) -> bool:
    key = storage.expected_sample_key(run_id)
    if not storage.file_exists(C.BUCKET_MODELS, key):
        return False
    return json.loads(storage.download_bytes(C.BUCKET_MODELS, key)).get("datasetPreprocessing") == recipe


async def _load_replay(run: TrainingRun, task: str) -> Replay | None:
    recipe = await replay_recipe(run.dataset_version_id)
    if not recipe or not recipe["ops"]:
        return None
    raw = await raw_sample_input(run.dataset_version_id)
    if raw is None:
        return None
    return Replay(recipe, raw, get_task_descriptor(task).modality)


async def run_export(export_id: uuid.UUID) -> None:
    """Run a claimed export job. Raises on failure; the dispatcher then calls handle_failure."""
    async with get_sessionmaker()() as s:
        row = await s.get(ModelExport, export_id)
        run = await s.get(TrainingRun, row.run_id) if row else None
        project = await s.get(Project, run.project_id) if run else None
    if row is None or run is None or project is None:
        return
    row_task = project.task
    run_id = str(row.run_id)
    export_format = find_export_format(row.format)
    if export_format is None:
        # The plugin class was removed between enqueue and run; retrying cannot help.
        raise ValueError(f"Export format {row.format!r} is no longer installed")
    backend = get_backend(run.backend)
    artifact = backend.artifacts[export_format.artifact]
    logger.info(
        "Starting export %s for run %s (format %s, backend %s, artifact %s)",
        export_id, run_id, row.format, backend.id, artifact.id,
    )  # fmt: skip

    # Fills in the recipe for a snapshot built before recipes were stored, which assembling the bundle needs.
    replay = await _load_replay(run, row_task)
    converted = await run_in_executor(
        None, storage.file_exists, C.BUCKET_MODELS, storage.export_key(run_id, artifact.filename)
    )
    # An artifact converted before replay existed has a golden sample made from a preprocessed input: convert
    # again to replace it with one made from the raw input.
    if converted and replay is not None:
        converted = await run_in_executor(None, _golden_is_raw, run_id, replay.recipe["recipe"])
    if not converted:
        dataset_key = storage.snapshot_parquet_key(str(run.dataset_version_id))
        # Loading the model re-reads a custom model's files from the path the run was trained with.
        await ensure_run_custom_model(run.id)
        await run_in_executor(
            export_executor,
            _convert,
            run_id,
            backend,
            export_format.artifact,
            dataset_key,
            str(export_id),
            replay,
        )

    # Guarded: only a job still in `converting` may advance. Zero rows means it was recovered or
    # failed by someone else in the meantime, so do nothing further.
    async with get_sessionmaker()() as s:
        moved = await s.execute(
            sa.update(ModelExport)
            .where(ModelExport.id == export_id, ModelExport.status == "converting")
            .values(status="assembling")
            .returning(ModelExport.id)
        )
        advanced = moved.first() is not None
        await s.commit()
    if not advanced:
        return

    # Owns the final ready / failed transition and never raises.
    await bundle.build_bundle(export_id)


async def handle_failure(job_id: uuid.UUID, exc: BaseException) -> None:
    """An attempt failed: retry after a delay, or fail for good once attempts are exhausted."""
    error = f"{type(exc).__name__}: {exc}"
    logger.error("Export %s failed: %s", job_id, error)
    await queue.release_or_fail(queue.EXPORT, job_id, error, final_values={"failed_message": error[:500]})
