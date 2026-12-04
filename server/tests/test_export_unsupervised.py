"""Exports of clustering, anomaly detection and regression models: the converted graph matches scikit-learn, the Python
client built into a bundle answers like the platform, and the bundle's own verify script passes."""

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
import pytest

from omnitrain.domain.task_registry import get_task_descriptor
from omnitrain.plugins.backends.scikit import SklearnBackend, artifacts, estimators
from omnitrain.plugins.backends.scikit.manifest import build_preprocessing_manifest
from omnitrain.plugins.backends.scikit.model import SklearnLoadedModel
from omnitrain.plugins.export import bundle as B
from omnitrain.plugins.export.registry import list_export_formats

ROWS = [{"x1": 0.1, "x2": 0.3}, {"x1": 6.2, "x2": 5.8}, {"x1": 40.0, "x2": -35.0}, {"x1": float("nan"), "x2": 6.0}]


def training_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    centres = rng.integers(0, 3, 150) * 6.0
    return pd.DataFrame({"x1": centres + rng.normal(0, 0.8, 150), "x2": centres + rng.normal(0, 0.8, 150)})


def a_model(kind: str, model_id: str) -> tuple[SklearnLoadedModel, dict]:
    config = {"task": kind, "model": model_id, "params": {}, "inputColumns": ["x1", "x2"], "seed": 0}
    if kind == "cluster":
        config["params"] = {"nClusters": 3}
    if model_id == "local_outlier_factor":
        config["params"] = {"nNeighbors": 10}
    x = training_table()
    estimator = estimators.build_estimator(config)
    if kind == "regress":
        estimator.fit(x, 3 * x["x1"] * 1000 - x["x2"])  # large values: the verify script's tolerance is relative
    else:
        estimator.fit(x)
    name = {"cluster": "cluster", "anomaly": "anomaly", "regress": "target"}[kind]
    meta = {"task": kind, "inputKind": "record", "inputColumns": ["x1", "x2"], "outputName": name, "names": []}
    if kind == "cluster":
        meta["names"] = ["0", "1", "2"]
        meta["affinity"] = "probability" if model_id == "gaussian_mixture" else "negative_distance"
    if kind == "anomaly":
        meta["threshold"] = 0.0
    return SklearnLoadedModel(estimator, meta), config


MODELS = [
    ("cluster", "kmeans"),
    ("cluster", "gaussian_mixture"),
    ("anomaly", "isolation_forest"),
    ("anomaly", "local_outlier_factor"),
    ("regress", "ridge"),
]


def write_bundle(tmp_path: Path, model: SklearnLoadedModel, config: dict, fmt: str = "python_devkit") -> Path:
    onnx_path = artifacts.convert(model, "onnx", str(tmp_path / "work"))
    row = ROWS[1]
    golden_values = model.golden_prediction(model.predict(pd.DataFrame([row])))
    expected = {"outputColumn": model.output.name, "outputType": model.output.kind, "predictions": golden_values}
    files = B.assemble_files(
        run_name="r", task_label="t", format_id=fmt, model=Path(onnx_path),
        preprocessing=build_preprocessing_manifest("r", config, model.meta),
        golden=B.GoldenSample(B.to_bundle_local(expected, "input.json"), "input.json", json.dumps(row).encode()),
    )  # fmt: skip
    root = tmp_path / "bundle"
    for f in files:
        (root / f.path).parent.mkdir(parents=True, exist_ok=True)
        (root / f.path).write_bytes(f.read_bytes())
    return root


def python_client(root: Path):
    module = types.ModuleType("omnitrain_client_under_test")
    module.__file__ = str(root / "omnitrain_client.py")  # the client finds its model files beside itself
    exec(compile((root / "omnitrain_client.py").read_text(encoding="utf-8"), "client", "exec"), module.__dict__)  # noqa: S102
    return module.OmniTrainClient(root / "model.onnx", root / "preprocessing.json")


def run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize(("kind", "model_id"), MODELS)
def test_the_graph_and_the_bundled_client_answer_like_the_platform(tmp_path, kind, model_id):
    model, config = a_model(kind, model_id)
    root = write_bundle(tmp_path, model, config)

    session = onnxruntime.InferenceSession(str(root / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == [model.output.name]
    client = python_client(root)
    for row in ROWS:
        platform = model.golden_prediction(model.predict(pd.DataFrame([row])))
        answer = client.predict(dict(row), top_k=3)
        if kind == "anomaly":
            assert answer["anomalyScore"] == pytest.approx(platform["anomalyScore"], rel=1e-4, abs=1e-3)
            assert answer["isAnomaly"] == (platform["anomalyScore"] > 0)
        elif kind == "regress":
            assert answer["value"] == pytest.approx(platform["target"], rel=1e-4, abs=1e-3)
        else:
            assert list(answer)[0] == list(platform)[0]
            for name, value in platform.items():
                assert answer[name] == pytest.approx(value, rel=1e-4, abs=1e-3)

    done = run(root, "verify.py")
    assert done.returncode == 0 and "OK" in done.stdout, done.stdout + done.stderr
    example = run(root, "example.py", json.dumps(ROWS[2]))
    assert example.returncode == 0 and example.stdout.strip(), example.stderr


def test_verify_fails_when_the_answer_differs(tmp_path):
    model, config = a_model("anomaly", "isolation_forest")
    root = write_bundle(tmp_path, model, config)
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    expected["predictions"]["anomalyScore"] += 0.5
    (root / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
    done = run(root, "verify.py")
    assert done.returncode == 1 and "MISMATCH" in done.stdout


@pytest.mark.parametrize("task", ["tabular_clustering", "tabular_anomaly_detection"])
def test_every_client_understands_the_output_and_is_offered(task):
    offered = {f.id for f in list_export_formats(get_task_descriptor(task), SklearnBackend)}
    assert offered == {
        "onnx", "python_devkit", "typescript_devkit", "csharp_devkit", "java_devkit", "pwa_app", "flutter_app",
    }  # fmt: skip


@pytest.mark.parametrize(("kind", "model_id"), [("cluster", "kmeans"), ("anomaly", "isolation_forest")])
def test_each_readme_describes_its_output(tmp_path, kind, model_id):
    model, config = a_model(kind, model_id)
    for fmt in ("python_devkit", "typescript_devkit"):
        readme = (write_bundle(tmp_path / fmt, model, config, fmt) / "README.md").read_text(encoding="utf-8")
        assert ("{cluster: affinity}" if kind == "cluster" else "isAnomaly") in readme


def test_the_cluster_manifest_is_not_read_as_a_classifier():
    model, config = a_model("cluster", "kmeans")
    output = build_preprocessing_manifest("r", config, model.meta)["outputs"][0]
    assert output["type"] == "cluster" and output["clusters"] == ["0", "1", "2"] and "classes" not in output
