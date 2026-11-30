"""Make YOLO runs trained before weights were stored as safetensors usable again.

    cd server && uv run python scripts/yolo_legacy_safetensors.py            # say what it would do
    cd server && uv run python scripts/yolo_legacy_safetensors.py --apply    # do it

Such a run only has `best.pt`, which nothing loads any more because reading one unpickles it. This converts it
**only for runs this server trained itself** (`worker_id` is null): those files were written by this process. A run a
remote worker trained is listed and left alone, since its `.pt` cannot be trusted; train it again.

It needs the same environment as the API (database and S3). `best.pt` is left in storage, where nothing reads it.
Restart the API afterwards if it was running.
"""

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sqlalchemy as sa  # noqa: E402

from omnitrain.core import constants as C  # noqa: E402
from omnitrain.db.base import dispose_engine, get_sessionmaker  # noqa: E402
from omnitrain.db.models import TrainingRun  # noqa: E402
from omnitrain.plugins.backends.yolo import runtime, weights  # noqa: E402
from omnitrain.services import storage  # noqa: E402
from omnitrain.settings import get_settings  # noqa: E402


async def yolo_runs() -> list[TrainingRun]:
    async with get_sessionmaker()() as session:
        query = sa.select(TrainingRun).where(TrainingRun.backend == "yolo", TrainingRun.status == "succeeded")
        runs = list((await session.execute(query.order_by(TrainingRun.created_at))).scalars())
    await dispose_engine()
    return runs


def convert(run: TrainingRun, apply: bool) -> str:
    """What happened (or would happen) to one run."""
    prefix = storage.training_results_prefix(str(run.id))
    keys = set(storage.list_keys(C.BUCKET_TRAINING, prefix))
    if prefix + runtime.WEIGHTS_FILENAME in keys:
        return "already converted"
    if run.worker_id is not None:
        return "SKIPPED: trained by a remote worker, so its checkpoint is not trusted; train it again"
    if prefix + "best.pt" not in keys:
        return "SKIPPED: no best.pt in its results"
    if not apply:
        return "would convert"

    runtime.configure()
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        checkpoint = storage.download_file(C.BUCKET_TRAINING, prefix + "best.pt", str(directory / "best.pt"))
        meta_path = storage.download_file(
            C.BUCKET_TRAINING, prefix + runtime.METADATA_FILENAME, str(directory / runtime.METADATA_FILENAME)
        )
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        meta["architecture"] = weights.check_architecture((run.config or {}).get("model"), meta["task"])
        converted = directory / runtime.WEIGHTS_FILENAME
        weights.save_safetensors(checkpoint, str(converted))
        # Prove it loads before anything is written back.
        weights.load_network(converted, meta["architecture"], meta["task"], list(meta["names"]), meta["imgsz"])
        Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        storage.upload_file(C.BUCKET_TRAINING, prefix + runtime.METADATA_FILENAME, meta_path)
        storage.upload_file(C.BUCKET_TRAINING, prefix + runtime.WEIGHTS_FILENAME, str(converted))
    # A copy of the old results may be cached locally, and the cache is not re-checked against storage.
    shutil.rmtree(get_settings().temp_dir / "models" / str(run.id), ignore_errors=True)
    return "converted"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="convert; without this, only report")
    args = parser.parse_args()

    runs = asyncio.run(yolo_runs())
    failed = 0
    for run in runs:
        try:
            outcome = convert(run, args.apply)
        except Exception as e:  # one broken run must not stop the rest
            failed += 1
            outcome = f"FAILED: {type(e).__name__}: {e}"
        print(f"{run.id}  {outcome}")
    print(f"{len(runs)} succeeded YOLO run(s) checked, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
