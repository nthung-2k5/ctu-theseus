"""Fetch a trained run's metadata file (if its backend needs one) and hand it, with the compiled
config, to the run's backend to build the preprocessing.json.

training_runs.config (Postgres) is the exact compiled config; the second input, when a backend
declares one (`TrainerBackend.metadata_filename`, e.g. the `names.json` the PyTorch backend writes), is an
S3 object under the run's results prefix. Which parts of that combination matter, and how (e.g.
the class order MUST come from the metadata file, never from the label_classes table), is entirely up to
the backend — see backends/pytorch/manifest.py for the reference implementation.
"""

import asyncio
import json
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from omnitrain.core import constants as C
from omnitrain.db.models import DatasetVersion, TrainingRun
from omnitrain.plugins.backends.registry import get_backend
from omnitrain.services import storage


def find_metadata_key(keys: list[str], suffix: str) -> str | None:
    return next((k for k in keys if k.endswith(suffix)), None)


async def extract_preprocessing(session: AsyncSession, run_id: uuid.UUID) -> dict[str, Any]:
    run = await session.get(TrainingRun, run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    backend = get_backend(run.backend)
    loop = asyncio.get_running_loop()

    meta = None
    if backend.metadata_filename:
        keys = await loop.run_in_executor(
            None, storage.list_keys, C.BUCKET_TRAINING, storage.training_results_prefix(str(run_id))
        )
        meta_key = find_metadata_key(keys, backend.metadata_filename)
        if meta_key:
            raw = await loop.run_in_executor(None, storage.download_bytes, C.BUCKET_TRAINING, meta_key)
            meta = json.loads(raw)

    manifest = backend.preprocessing_manifest(str(run_id), run.config or {}, meta)
    replay = await _dataset_preprocessing(session, run.dataset_version_id)
    if replay:
        # What a client must do to a raw input BEFORE the model's own recipe above: the snapshot's preprocessing.
        manifest["datasetPreprocessing"] = replay
    return manifest


async def _dataset_preprocessing(session: AsyncSession, version_id: uuid.UUID) -> dict[str, Any] | None:
    version = await session.get(DatasetVersion, version_id)
    if version is None or not version.preprocessing_config:
        return None
    if version.preprocessing_replay is None:
        # The export job fills it in first (services/preprocessing.replay_recipe). Leaving it out instead would
        # ship a client that silently feeds the model raw inputs.
        raise ValueError(f"Snapshot {version_id} has preprocessing but no stored recipe to put in the bundle")
    return version.preprocessing_replay if version.preprocessing_replay["ops"] else None
