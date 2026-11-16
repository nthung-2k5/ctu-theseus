"""E6 (deployment): how long does a trained model take to answer, in the two ways the platform serves it?

The platform serves a trained model in two ways:

  * on the platform itself: in-app inference and the `/api/v1/predict` API both call the backend's `LoadedModel.predict`
    on a model kept in an in-memory cache (`services/inference.py`, `services/model_cache.py`);
  * off the platform: an export bundle runs the ONNX graph with ONNX Runtime, which is what every generated client does.

For the same four tabular models as E5 (scikit-learn and PyTorch, on Wine and Digits) this script measures, on the
machine it runs on:

  * cold start: loading the trained model from its results folder (`backend.load`) and opening an ONNX Runtime session;
  * warm latency of ONE row, the shape of a single prediction request: `LoadedModel.predict` and the ONNX graph,
    median (p50) and 95th percentile (p95) over REPEATS calls after WARMUP calls;
  * throughput of a batch of BATCH rows (the batch endpoint's shape), as rows per second.

What it does NOT measure: HTTP, authentication, the API-key rate limiter, the cache's S3 download of a model, or
concurrent requests. Those add to the numbers here; they are what a load test of the running service would give.
"""

import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from _common import save
from e5_end_to_end import BACKENDS, build_table, ensure_server_on_path, onnx_logits, train_and_export

WARMUP = 20
REPEATS = 300
BATCH = 256


def timed(fn: Any, repeats: int) -> list[float]:
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000.0)
    return out


def summary(ms: list[float]) -> dict[str, float]:
    ordered = sorted(ms)
    return {"p50Ms": statistics.median(ordered), "p95Ms": ordered[int(0.95 * (len(ordered) - 1))]}


def measure(name: str, loader: Any, class_names: list[str]) -> dict[str, Any]:
    import onnxruntime as ort

    from omnitrain.core import constants as C
    from omnitrain.plugins.backends.registry import get_backend

    data = loader()
    frame = build_table(data.data.astype(float), data.target, class_names)
    features = [c for c in frame.columns if c.startswith("f")]
    test = frame[frame[C.SPLIT_COLUMN_NAME] == "test"]
    one_row = test[features].iloc[:1]
    batch = test[features].sample(n=BATCH, replace=True, random_state=0)
    matrix_one = one_row.to_numpy(dtype=float)
    matrix_batch = batch.to_numpy(dtype=float)

    per_backend: dict[str, Any] = {}
    for backend_id in BACKENDS:
        work = tempfile.mkdtemp(prefix=f"e6_{backend_id}_{name}_")
        try:
            built = train_and_export(backend_id, frame, list(class_names), work)
            backend = get_backend(backend_id)
            kept = str(Path(work) / "kept")

            start = time.perf_counter()
            model = backend.load(kept)
            load_ms = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            ort.InferenceSession(built["onnx"], providers=["CPUExecutionProvider"])
            session_ms = (time.perf_counter() - start) * 1000.0

            timed(lambda: model.predict(one_row), WARMUP)
            platform_one = summary(timed(lambda: model.predict(one_row), REPEATS))
            timed(lambda: onnx_logits(built["onnx"], features, matrix_one), WARMUP)

            # A client opens its session once; time the graph alone with a reused session.
            session = ort.InferenceSession(built["onnx"], providers=["CPUExecutionProvider"])
            inputs = session.get_inputs()

            def feed(matrix: np.ndarray) -> dict[str, np.ndarray]:
                out = {}
                for spec in inputs:
                    values = matrix[:, features.index(spec.name)].astype(np.float32)
                    out[spec.name] = values.reshape(-1, 1) if len(spec.shape) == 2 else values
                return out

            one_feed, batch_feed = feed(matrix_one), feed(matrix_batch)
            timed(lambda: session.run(None, one_feed), WARMUP)
            onnx_one = summary(timed(lambda: session.run(None, one_feed), REPEATS))

            platform_batch_ms = statistics.median(timed(lambda: model.predict(batch), 20))
            onnx_batch_ms = statistics.median(timed(lambda: session.run(None, batch_feed), 20))

            per_backend[backend_id] = {
                "model": built["config"]["model"],
                "coldLoadModelMs": load_ms,
                "coldOnnxSessionMs": session_ms,
                "platformOneRow": platform_one,
                "onnxOneRow": onnx_one,
                "platformBatchRowsPerSecond": BATCH / (platform_batch_ms / 1000.0),
                "onnxBatchRowsPerSecond": BATCH / (onnx_batch_ms / 1000.0),
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return {"dataset": name, "classes": len(class_names), "features": len(features), "backends": per_backend}


def main() -> None:
    ensure_server_on_path()
    from sklearn.datasets import load_digits, load_wine

    rows = [
        measure("wine", load_wine, ["cultivar_zeta", "cultivar_alpha", "cultivar_mid"]),
        measure("digits", load_digits, ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]),
    ]
    import os
    import platform

    save(
        "e6_deployment_latency",
        {
            "rows": rows,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "batch": BATCH,
            "cpu": platform.processor(),
            "cpuCount": os.cpu_count(),
        },
    )
    for r in rows:
        for b, v in r["backends"].items():
            print(
                f"  {r['dataset']:7s} {b:8s} load {v['coldLoadModelMs']:7.1f} ms  session {v['coldOnnxSessionMs']:6.1f} ms  "
                f"platform p50/p95 {v['platformOneRow']['p50Ms']:.2f}/{v['platformOneRow']['p95Ms']:.2f} ms  "
                f"onnx p50/p95 {v['onnxOneRow']['p50Ms']:.3f}/{v['onnxOneRow']['p95Ms']:.3f} ms  "
                f"batch {v['platformBatchRowsPerSecond']:.0f} / {v['onnxBatchRowsPerSecond']:.0f} rows/s"
            )


if __name__ == "__main__":
    main()
