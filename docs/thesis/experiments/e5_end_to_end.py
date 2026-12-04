"""E5 (RQ2, principles 1 and 2): train real models with the platform's tabular backends, export them, and check them.

E2c computed how often two class lists disagree. This experiment looks at the thing itself. For two public tabular
datasets and BOTH backends that train a table (scikit-learn, the default, and PyTorch) it

  1. builds a snapshot-shaped table (feature columns, a class column of real NAMES, the `split` column),
  2. compiles the platform's training config from nothing but that description (the backend's own `compile`),
     handing it the class list in a deliberately non-alphabetical "creation order", as a snapshot would,
  3. trains with `<Backend>.train`, through the same `TrainContext` the training lane builds. The backend writes its
     result with `storage.upload_dir` and reads the snapshot with `pandas.read_parquet`; both are pointed at local
     folders here (the only two seams), so no database or object store is involved,
  4. exports the ONNX graph with `<Backend>.convert` and builds `preprocessing.json` with
     `<Backend>.preprocessing_manifest`, the file a generated client reads its class list from,
  5. plays a client: runs the ONNX graph with onnxruntime on the held-out rows, feeds raw numbers (both backends do
     their own imputation and scaling INSIDE the graph, so the manifest asks a client to do nothing), and names the
     predicted class with
     (a) the class list of the manifest (read from the trained model's own metadata, the platform's rule) and
     (b) the list a client would get from the `label_classes` table, in three situations: still the creation order of
         the snapshot, since reordered alphabetically, and since reordered at random.

It reports the share of held-out rows whose predicted NAME equals the true name for each list, and whether the ONNX
graph agrees with the backend's own predictions. Two side measurements use the same data:

  * Does the backend fit its feature statistics on the train split only? (the stored mean against the train-only and
    the all-rows mean, for the PyTorch backend's spec and for the scaler inside the scikit-learn pipeline). If it did
    not, the leak E2b prices would also be present inside the backend.
  * What does a snapshot-level preprocessing op cost when the model is served without it, and does the platform's
    replay give that cost back? The data is standardised with the platform's `Standardize` op (fitted on the train
    split) before training. The held-out rows are then scored four ways:
      (a) standardised by this script and fed to the ONNX graph: the reference,
      (b) raw, straight into the graph: what a server or client that does not replay the op would do,
      (c) raw, through the platform's own serving code (`services/inference._prepared_frame`, given the recipe as
          the snapshot build stores it) and the loaded model,
      (d) raw, through the shipped Python client, which reads the recipe from `preprocessing.json`
          (`datasetPreprocessing`).
    For (c) and (d) it also records the share of rows whose predicted name equals (a)'s.

Not measured: image, text or audio tasks; a model good enough to matter (a few epochs on small tables is enough to see
whether the names are right); the HTTP routes and the bundle assembly themselves (they need the database).
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from _common import ROOT, save
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split

EPOCHS = 25
SEED = 7
BACKENDS = ("sklearn", "pytorch")


def ensure_server_on_path() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "server"))


def build_table(x: np.ndarray, y: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    from omnitrain.core import constants as C

    idx = np.arange(len(x))
    train_idx, rest = train_test_split(idx, test_size=0.4, random_state=SEED, stratify=y)
    val_idx, test_idx = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=y[rest])
    split = np.array(["train"] * len(x), dtype=object)
    split[val_idx] = "validation"
    split[test_idx] = "test"
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    frame["class"] = [class_names[c] for c in y]
    frame[C.SPLIT_COLUMN_NAME] = split
    return frame


class LocalSeams:
    """Point the two I/O seams of a backend's training at local folders for the duration of a `with` block."""

    def __init__(self, frame: pd.DataFrame, kept: Path) -> None:
        self.frame, self.kept = frame, kept
        self._saved: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> "LocalSeams":
        from omnitrain.services import storage

        original_read = pd.read_parquet
        frame, kept = self.frame, self.kept

        def fake_read(uri: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
            return frame.copy()

        def fake_upload_dir(bucket: str, prefix: str, local_dir: str, **kw: Any) -> int:
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(local_dir, kept)
            return sum(1 for _ in kept.rglob("*") if _.is_file())

        self._saved = [(pd, "read_parquet", original_read), (storage, "upload_dir", storage.upload_dir)]
        pd.read_parquet = fake_read  # type: ignore[assignment]
        storage.upload_dir = fake_upload_dir  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        for module, name, value in self._saved:
            setattr(module, name, value)


def train_and_export(backend_id: str, frame: pd.DataFrame, creation_order: list[str], workdir: str) -> dict[str, Any]:
    """Train through the backend and return the model, its ONNX path, the manifest and the stored metadata."""
    from omnitrain.domain.task_registry import TASK_REGISTRY, ColumnSpec, SnapshotContext
    from omnitrain.plugins.backends.base import TrainContext
    from omnitrain.plugins.backends.registry import get_backend

    backend = get_backend(backend_id)
    task = TASK_REGISTRY["tabular_classification"]
    features = [c for c in frame.columns if c.startswith("f")]
    ctx = SnapshotContext(
        columns=[*task.columns, *[ColumnSpec(name=f, kind="scalar") for f in features]],
        label_class_names=list(creation_order),
        class_counts=frame["class"].value_counts().to_dict(),
    )
    selection: dict[str, Any] = {"seed": SEED}
    if backend_id == "pytorch":
        selection["epochs"] = EPOCHS
    config = backend.compile(task, ctx, backend.Hyperparameters(**selection))
    reported: list[tuple[int, str, dict[str, float]]] = []
    kept = Path(workdir) / "kept"
    run = TrainContext(
        run_id="e5",
        config=config,
        dataset_uri=os.path.join(workdir, "dataset.parquet"),
        output_uri=os.path.join(workdir, "out"),
        workdir=os.path.join(workdir, "work"),
        _heartbeat=lambda: None,
        _check_abort=lambda: None,
        _report=lambda epoch, split, metrics: reported.append((epoch, split, metrics)),
    )
    with LocalSeams(frame, kept):
        model = backend.train(run)
    meta = json.loads((kept / backend.metadata_filename).read_text(encoding="utf-8"))
    onnx_path = backend.convert(model, "onnx", workdir)
    manifest = backend.preprocessing_manifest("e5", config, meta)
    return {
        "model": model,
        "onnx": onnx_path,
        "manifest": manifest,
        "meta": meta,
        "config": config,
        "epochs": max((e for e, _, _ in reported), default=0),
    }


def manifest_classes(manifest: dict[str, Any]) -> list[str]:
    """The class list a client reads out of `preprocessing.json`, wherever the manifest puts it."""

    def find(node: Any) -> list[str] | None:
        if isinstance(node, dict):
            for key in ("classes", "labels"):
                if isinstance(node.get(key), list) and all(isinstance(v, str) for v in node[key]):
                    return node[key]
            for v in node.values():
                got = find(v)
                if got:
                    return got
        elif isinstance(node, list):
            for v in node:
                got = find(v)
                if got:
                    return got
        return None

    got = find(manifest)
    assert got, f"no class list in the manifest: {list(manifest)}"
    return got


def manifest_normalises(manifest: dict[str, Any]) -> bool:
    """Does the manifest ask a client to normalise any input itself? (It must not: the graph does it.)"""
    return any("numberNormalization" in entry for entry in manifest.get("inputs", []))


def onnx_logits(path: str, features: list[str], matrix: np.ndarray) -> np.ndarray:
    """What a generated client does for a table: one raw float tensor per column, named by the column."""
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feed = {}
    for spec in session.get_inputs():
        col = features.index(spec.name)
        values = matrix[:, col].astype(np.float32)
        feed[spec.name] = values.reshape(-1, 1) if len(spec.shape) == 2 else values
    outputs = session.run(None, feed)
    names = [o.name for o in session.get_outputs()]
    # Both backends name their one output after the label column ("class"); fall back to the first output.
    return np.asarray(outputs[names.index("class")] if "class" in names else outputs[0], dtype=float)


def name_accuracy(predicted_idx: np.ndarray, class_list: list[str], true_names: np.ndarray) -> float:
    return float(np.mean([class_list[i] == t for i, t in zip(predicted_idx, true_names, strict=True)]))


def stored_statistics_check(backend_id: str, frame: pd.DataFrame, creation_order: list[str], workdir: str) -> dict[str, Any]:
    """Compare the mean a backend stores for each feature with the train-only and the all-rows mean.

    PyTorch keeps the mean in `names.json` (it is applied inside the network). scikit-learn keeps it in the fitted
    `StandardScaler`, which only the logistic-regression pipeline has, so that model is trained for this check."""
    from omnitrain.core import constants as C

    features = [c for c in frame.columns if c.startswith("f")]
    train = frame[frame[C.SPLIT_COLUMN_NAME] == "train"]
    if backend_id == "pytorch":
        built = train_and_export("pytorch", frame, creation_order, workdir)
        stored = np.array(built["meta"]["mean"], dtype=float)
    else:
        from omnitrain.domain.task_registry import TASK_REGISTRY, ColumnSpec, SnapshotContext
        from omnitrain.plugins.backends.base import TrainContext
        from omnitrain.plugins.backends.scikit import SklearnBackend, estimators

        task = TASK_REGISTRY["tabular_classification"]
        ctx = SnapshotContext(
            columns=[*task.columns, *[ColumnSpec(name=f, kind="scalar") for f in features]],
            label_class_names=list(creation_order),
            class_counts=frame["class"].value_counts().to_dict(),
        )
        config = SklearnBackend.compile(
            task, ctx, SklearnBackend.Hyperparameters(model_id="logistic_regression", seed=SEED)
        )
        kept = Path(workdir) / "kept_lr"
        run = TrainContext(
            run_id="e5-stats",
            config=config,
            dataset_uri="x",
            output_uri="y",
            workdir=os.path.join(workdir, "work_lr"),
            _heartbeat=lambda: None,
            _check_abort=lambda: None,
            _report=lambda *a: None,
        )
        with LocalSeams(frame, kept):
            SklearnBackend.train(run)
        pipeline = estimators.load(str(kept))
        stored = np.asarray(pipeline.named_steps["scale"].mean_, dtype=float)
    scale = frame[features].std(ddof=0).to_numpy(dtype=float)
    scale = np.where(scale > 0, scale, 1.0)
    rel_train = np.abs(stored - train[features].mean().to_numpy(dtype=float)) / scale
    rel_all = np.abs(stored - frame[features].mean().to_numpy(dtype=float)) / scale
    return {
        "features": len(features),
        "storedMeanVsTrainOnly": float(rel_train.mean()),
        "storedMeanVsAllRows": float(rel_all.mean()),
    }


def client_class() -> Any:
    """The generated Python client, executed from its template (an import would leave a cache among the templates)."""
    import types

    template = ROOT / "server/omnitrain/plugins/export/templates/python/omnitrain_client.py"
    module = types.ModuleType("omnitrain_client_e5")
    module.__file__ = str(template)
    exec(compile(template.read_text(encoding="utf-8"), module.__file__, "exec"), module.__dict__)  # noqa: S102
    return module.OmniTrainClient


def stored_recipe(train_records: list[dict[str, float]]) -> dict[str, Any]:
    """What `build_snapshot` stores on a snapshot built with Standardize: the op and the values fitted on the train
    split, as JSON."""
    from omnitrain.plugins.preprocessing.config import PreprocessingConfig
    from omnitrain.plugins.preprocessing.pipeline import build_plan, replay_recipe_of

    config = PreprocessingConfig.model_validate({"ops": [{"id": "tabular_standardize"}]})
    return json.loads(json.dumps(replay_recipe_of(build_plan(config, train_records))))


def served_through_replay(
    built: dict[str, Any], recipe: dict[str, Any], raw: pd.DataFrame, workdir: str
) -> tuple[list[str], list[str]]:
    """The names predicted for the RAW rows by (c) the platform's serving code and (d) the generated Python client."""
    from omnitrain.plugins.preprocessing.pipeline import replay_ops
    from omnitrain.services.inference import _prepared_frame

    model = built["model"]
    prepared = _prepared_frame(replay_ops(recipe), "tabular", raw, model.input_columns)
    platform = model.predict(prepared)["class_predictions"].astype(str).tolist()

    manifest_path = Path(workdir) / "preprocessing.json"
    manifest_path.write_text(json.dumps({**built["manifest"], "datasetPreprocessing": recipe}), encoding="utf-8")
    client = client_class()(model_path=built["onnx"], preprocessing_path=manifest_path)
    from_client = []
    for row in raw.to_dict("records"):
        scores = client.predict(row, top_k=1)
        from_client.append(next(iter(scores)))
    return platform, from_client


def run_dataset(name: str, loader: Any, class_names: list[str]) -> dict[str, Any]:
    from omnitrain.core import constants as C
    from omnitrain.plugins.preprocessing.ops.tabular import Standardize

    data = loader()
    x, y = data.data.astype(float), data.target
    frame = build_table(x, y, class_names)
    features = [c for c in frame.columns if c.startswith("f")]
    # The order the user created the classes in: deliberately not alphabetical, so the two backends differ.
    creation_order = list(class_names)
    rng = np.random.default_rng(SEED)
    random_order = list(rng.permutation(creation_order))
    db_lists = {
        "creation": creation_order,
        "alphabetical": sorted(creation_order),
        "random": random_order,
    }
    test = frame[frame[C.SPLIT_COLUMN_NAME] == "test"]
    true_names = test["class"].to_numpy()
    matrix = test[features].to_numpy(dtype=float)

    per_backend: dict[str, Any] = {}
    for backend_id in BACKENDS:
        work = tempfile.mkdtemp(prefix=f"e5_{backend_id}_{name}_")
        try:
            built = train_and_export(backend_id, frame, creation_order, work)
            model = built["model"]
            logits = onnx_logits(built["onnx"], features, matrix)
            pred_idx = logits.argmax(axis=1)
            manifest_list = manifest_classes(built["manifest"])
            model_list = list(model.output.labels)
            assert manifest_list == model_list, "the manifest must carry the trained model's own class order"
            own = model.predict(test[features])["class_predictions"].astype(str).to_numpy()
            platform_accuracy = name_accuracy(pred_idx, manifest_list, true_names)
            own_accuracy = float(np.mean(own == true_names))
            onnx_vs_own = float(np.mean([manifest_list[i] == n for i, n in zip(pred_idx, own, strict=True)]))
            database = {
                label: {
                    "orderIdenticalToModel": order == model_list,
                    "nameAccuracy": name_accuracy(pred_idx, order, true_names),
                }
                for label, order in db_lists.items()
            }

            # Side measurement 1: where the backend's own statistics come from.
            work_stats = tempfile.mkdtemp(prefix=f"e5s_{backend_id}_{name}_")
            try:
                stats = stored_statistics_check(backend_id, frame, creation_order, work_stats)
            finally:
                shutil.rmtree(work_stats, ignore_errors=True)

            # Side measurement 2: snapshot preprocessing, served with and without the platform's replay.
            train_records = [
                {f: float(v) for f, v in zip(features, row, strict=True)}
                for row in frame.loc[frame[C.SPLIT_COLUMN_NAME] == "train", features].to_numpy()
            ]
            op = Standardize
            state = op.fit(train_records)
            params = op.Params()

            def standardise(m: np.ndarray, op: Any = op, state: Any = state, params: Any = params) -> np.ndarray:
                return np.array(
                    [
                        [op.apply({f: float(v) for f, v in zip(features, row, strict=True)}, params, state)[f] for f in features]
                        for row in m
                    ],
                    dtype=float,
                )

            std_frame = frame.copy()
            std_frame[features] = standardise(frame[features].to_numpy(dtype=float))
            work2 = tempfile.mkdtemp(prefix=f"e5k_{backend_id}_{name}_")
            try:
                built2 = train_and_export(backend_id, std_frame, creation_order, work2)
                list2 = manifest_classes(built2["manifest"])
                test_std = std_frame[std_frame[C.SPLIT_COLUMN_NAME] == "test"]
                reference_idx = onnx_logits(built2["onnx"], features, test_std[features].to_numpy(dtype=float)).argmax(
                    axis=1
                )
                acc_replayed = name_accuracy(reference_idx, list2, test_std["class"].to_numpy())
                acc_raw = name_accuracy(onnx_logits(built2["onnx"], features, matrix).argmax(axis=1), list2, true_names)
                reference = np.array([list2[i] for i in reference_idx], dtype=object)
                platform_names, client_names = served_through_replay(
                    built2, stored_recipe(train_records), test[features].reset_index(drop=True), work2
                )
                replay_arms = {
                    "servedThroughPlatformReplay": float(np.mean(np.array(platform_names, dtype=object) == true_names)),
                    "servedThroughPythonClient": float(np.mean(np.array(client_names, dtype=object) == true_names)),
                    "platformReplayAgreement": float(np.mean(np.array(platform_names, dtype=object) == reference)),
                    "pythonClientAgreement": float(np.mean(np.array(client_names, dtype=object) == reference)),
                }
            finally:
                shutil.rmtree(work2, ignore_errors=True)

            per_backend[backend_id] = {
                "model": built["config"]["model"],
                "epochsRun": built["epochs"],
                "manifestAsksForNormalisation": manifest_normalises(built["manifest"]),
                "modelOrder": model_list,
                "modelOrderIsCreationOrder": model_list == creation_order,
                "platformNameAccuracy": platform_accuracy,
                "backendOwnNameAccuracy": own_accuracy,
                "onnxAgreesWithBackend": onnx_vs_own,
                "databaseOrderNameAccuracy": {k: v["nameAccuracy"] for k, v in database.items()},
                "databaseOrderIdentical": {k: v["orderIdenticalToModel"] for k, v in database.items()},
                "statistics": stats,
                "skew": {"servedWithPreprocessing": acc_replayed, "servedRaw": acc_raw, **replay_arms},
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return {
        "dataset": name,
        "classes": len(class_names),
        "rows": len(frame),
        "testRows": int(len(test)),
        "creationOrder": creation_order,
        "backends": per_backend,
    }


def main() -> None:
    ensure_server_on_path()
    wine_names = ["cultivar_zeta", "cultivar_alpha", "cultivar_mid"]  # deliberately not alphabetical by target value
    digit_names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    rows = [run_dataset("wine", load_wine, wine_names), run_dataset("digits", load_digits, digit_names)]
    for r in rows:
        for backend_id, b in r["backends"].items():
            print(
                f"  {r['dataset']:7s} {backend_id:8s} K={r['classes']:2d} own {b['backendOwnNameAccuracy']:.3f} "
                f"platform {b['platformNameAccuracy']:.3f} onnx==own {b['onnxAgreesWithBackend']:.3f}  "
                + "  ".join(f"{k}={v:.3f}" for k, v in b["databaseOrderNameAccuracy"].items())
                + f"  skew with={b['skew']['servedWithPreprocessing']:.3f} raw={b['skew']['servedRaw']:.3f}"
                + f" replay={b['skew']['servedThroughPlatformReplay']:.3f}"
                + f" (agrees {b['skew']['platformReplayAgreement']:.3f})"
                + f" client={b['skew']['servedThroughPythonClient']:.3f}"
                + f" (agrees {b['skew']['pythonClientAgreement']:.3f})"
            )
            print("          stats", b["statistics"], "asks to normalise:", b["manifestAsksForNormalisation"])
    save("e5_end_to_end", {"rows": rows, "epochs": EPOCHS, "seed": SEED})


if __name__ == "__main__":
    main()
