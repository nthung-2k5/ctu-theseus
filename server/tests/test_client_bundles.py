"""The generated export clients, compiled and run: each bundle's own verify step against the platform's answer.

Slow and needs each client's toolchain (and its packages, fetched from the registries), so it is behind the `clients`
marker, left out of the default run: `uv run pytest -m clients tests/test_client_bundles.py`. A missing toolchain skips
its tests, unless OMNITRAIN_REQUIRE_TOOLCHAINS=1 (CI's `clients` job), where it fails them. The Python client is run
by the normal suite (test_export_*.py); here are the other languages. The PWA needs a browser: with CLIENT_BUNDLES_DIR
set, its bundles are written there for web/e2e/pwa-bundle.spec.ts to open.

The models are tiny and made here, with the platform's own preprocessing and runtime giving the expected answers: an
image classifier (its mean colour decides the class), a detector with fixed candidate boxes, scikit-learn table
models and a scikit-learn text model, whose graph tokenises the raw string itself.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from test_export_clients import TestBundles as DetectorBundles
from test_export_unsupervised import a_model, write_bundle

from omnitrain.plugins.backends.pytorch import images
from omnitrain.plugins.backends.pytorch.manifest import build_preprocessing_manifest as image_manifest
from omnitrain.plugins.backends.pytorch.spec import ImageSpec
from omnitrain.plugins.backends.scikit import estimators
from omnitrain.plugins.backends.scikit.model import SklearnLoadedModel
from omnitrain.plugins.export import bundle as B
from omnitrain.plugins.export.formats.csharp_devkit import CSharpDevkit
from omnitrain.plugins.export.formats.java_devkit import JavaDevkit

pytestmark = pytest.mark.clients

# The newest versions the TypeScript devkit's `bun add onnxruntime-node sharp` was checked with.
NODE_PACKAGES = ["onnxruntime-node@1.31.1", "sharp@0.35.5"]
CLASSES = ["red", "green", "blue"]
# The box in the 200 x 100 sample that the fake detector's one confident candidate stands for.
BOXES = [{"label": "cat", "confidence": 0.9, "box": {"x": 0.25, "y": 0.2, "w": 0.5, "h": 0.6}}]
CANDIDATES = [[32.0, 32.0, 32.0, 19.2, 0.88, 0.1]]
TABLE_MODELS = ["classifier", "ridge", "kmeans", "isolation_forest", "text_columns"]
# Everything but the image models: the tables and a TF-IDF text classifier.
SKLEARN_MODELS = [*TABLE_MODELS, "sklearn_text"]


def need(tool: str) -> str:
    found = shutil.which(tool)
    if found is None:
        if os.environ.get("OMNITRAIN_REQUIRE_TOOLCHAINS") == "1":
            pytest.fail(f"{tool} is not installed")
        pytest.skip(f"{tool} is not installed")
    return found


def run(command, cwd, timeout=900) -> str:
    done = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )
    assert done.returncode == 0, f"{command}\n{done.stdout}\n{done.stderr}"
    return done.stdout


def assert_verified(output: str) -> None:
    assert "OK" in output and "MISMATCH" not in output, output


# -- Bundles ------------------------------------------------------------------------------------


def mean_colour_model(path: Path) -> None:
    """An image classifier whose logits are the mean of each channel, scaled: what the picture's colour says."""
    weights = numpy_helper.from_array((np.eye(3, dtype=np.float32) * 4), "weights")
    axes = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("ReduceMean", ["image_path", "axes"], ["pooled"], keepdims=0),
        helper.make_node("MatMul", ["pooled", "weights"], ["class"]),
    ]
    graph = helper.make_graph(
        nodes,
        "mean_colour",
        [helper.make_tensor_value_info("image_path", TensorProto.FLOAT, ["batch", 3, 32, 32])],
        [helper.make_tensor_value_info("class", TensorProto.FLOAT, ["batch", 3])],
        [weights, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def assemble(root: Path, fmt: str, model: bytes, manifest: dict, golden: B.GoldenSample) -> Path:
    for f in B.assemble_files(
        run_name="Client check", task_label="t", format_id=fmt, model=model, preprocessing=manifest, golden=golden
    ):
        (root / f.path).parent.mkdir(parents=True, exist_ok=True)
        (root / f.path).write_bytes(f.read_bytes())
    return root


def image_bundle(workdir: Path, fmt: str) -> Path:
    spec = ImageSpec(size=32, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    meta = {**spec.to_meta(), "task": "classify", "imageColumn": "image_path", "outputName": "class", "names": CLASSES}
    workdir.mkdir(parents=True, exist_ok=True)
    mean_colour_model(workdir / "model.onnx")
    pixels = np.random.default_rng(5).integers(0, 120, (45, 61, 3), dtype=np.uint8)
    pixels[..., 1] += 100  # mostly green, so the answer is not a near tie
    sample = workdir / "input.png"
    Image.fromarray(pixels).save(sample)

    session = onnxruntime.InferenceSession(str(workdir / "model.onnx"), providers=["CPUExecutionProvider"])
    logits = session.run(["class"], {"image_path": images.preprocess(str(sample), spec)[None]})[0][0]
    probabilities = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    ranked = sorted(zip(CLASSES, probabilities, strict=True), key=lambda p: -p[1])
    expected = {"outputColumn": "class", "outputType": "classification",
                "predictions": {name: round(float(p), 4) for name, p in ranked}}  # fmt: skip
    golden = B.GoldenSample(B.to_bundle_local(expected, "input.png"), "input.png", sample.read_bytes())
    return assemble(
        workdir / "bundle", fmt, (workdir / "model.onnx").read_bytes(), image_manifest("r", {}, meta), golden
    )


def detector_bundle(workdir: Path, fmt: str) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    return DetectorBundles.detector_bundle(workdir, BOXES, CANDIDATES, fmt)


def text_column_bundle(workdir: Path, fmt: str) -> Path:
    """A table with a text column ("colour") that decides the class, as the scikit-learn backend trains one."""
    from omnitrain.plugins.backends.scikit import artifacts, data
    from omnitrain.plugins.backends.scikit.manifest import build_preprocessing_manifest

    rng = np.random.default_rng(3)
    colours = np.array(["red", "green", "blue", ""])[rng.integers(0, 4, 120)]
    frame = pd.DataFrame({"x1": rng.normal(0, 1, 120), "colour": colours})
    labels = np.where(frame["colour"] == "red", "warm", np.where(frame["x1"] > 0, "cool", "dark"))
    config = {"task": "classify", "model": "hist_gradient_boosting", "params": {}, "inputColumns": ["x1", "colour"],
              "textColumns": ["colour"]}  # fmt: skip
    estimator = estimators.build_estimator(config).fit(
        data.features(frame, "record", ["x1", "colour"], ["colour"]), labels
    )
    meta = {"task": "classify", "inputKind": "record", "inputColumns": ["x1", "colour"], "textColumns": ["colour"],
            "outputName": "class", "names": [str(c) for c in estimator.classes_]}  # fmt: skip
    model = SklearnLoadedModel(estimator, meta)
    row = {"x1": 0.7, "colour": "red"}
    workdir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifacts.convert(model, "onnx", str(workdir / "work"))
    expected = {"outputColumn": "class", "outputType": "classification",
                "predictions": model.golden_prediction(model.predict(pd.DataFrame([row])))}  # fmt: skip
    golden = B.GoldenSample(B.to_bundle_local(expected, "input.json"), "input.json", json.dumps(row).encode())
    return assemble(
        workdir / "bundle", fmt, Path(onnx_path).read_bytes(), build_preprocessing_manifest("r", config, meta), golden
    )


def sklearn_text_bundle(workdir: Path, fmt: str) -> Path:
    """A TF-IDF + logistic regression text classifier: its graph takes the raw string (onnxruntime's Tokenizer)."""
    from omnitrain.plugins.backends.scikit import artifacts
    from omnitrain.plugins.backends.scikit.manifest import build_preprocessing_manifest

    positive = ["good great fine", "great film good", "fine good plot", "really great fine acting"]
    negative = ["bad awful poor", "awful film bad", "poor bad plot", "really awful poor acting"]
    texts = (positive + negative) * 5
    labels = (["pos"] * 4 + ["neg"] * 4) * 5
    vectorizer = {"analyzer": "word", "ngramMax": 2, "maxFeatures": 1000, "minDf": 1, "sublinearTf": True}
    config = {"task": "classify", "model": "logistic_regression", "params": {}, "inputColumns": ["text"],
              "text": vectorizer}  # fmt: skip
    estimator = estimators.build_estimator(config).fit(pd.Series(texts), labels)
    meta = {"task": "classify", "inputKind": "text", "inputColumns": ["text"], "textColumns": [],
            "outputName": "class", "names": [str(c) for c in estimator.classes_]}  # fmt: skip
    model = SklearnLoadedModel(estimator, meta)
    sample = "Really GREAT, fine acting!"
    workdir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifacts.convert(model, "onnx", str(workdir / "work"))
    expected = {"outputColumn": "class", "outputType": "classification",
                "predictions": model.golden_prediction(model.predict(pd.DataFrame({"text": [sample]})))}  # fmt: skip
    golden = B.GoldenSample(B.to_bundle_local(expected, "input.txt"), "input.txt", sample.encode())
    return assemble(
        workdir / "bundle", fmt, Path(onnx_path).read_bytes(), build_preprocessing_manifest("r", config, meta), golden
    )


def table_bundle(workdir: Path, kind: str, fmt: str) -> Path:
    if kind == "text_columns":
        return text_column_bundle(workdir, fmt)
    if kind == "sklearn_text":
        return sklearn_text_bundle(workdir, fmt)
    if kind != "classifier":
        task = {"ridge": "regress", "kmeans": "cluster", "isolation_forest": "anomaly"}[kind]
        model, config = a_model(task, kind)
        return write_bundle(workdir, model, config, fmt)
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"x1": rng.normal(0, 4, 90), "x2": rng.normal(0, 4, 90)})
    labels = np.where(frame["x1"] > 0, "up", np.where(frame["x2"] > 0, "left", "down"))
    config = {"task": "classify", "model": "hist_gradient_boosting", "params": {}, "inputColumns": ["x1", "x2"]}
    estimator = estimators.build_estimator(config).fit(frame, labels)
    meta = {"task": "classify", "inputKind": "record", "inputColumns": ["x1", "x2"], "outputName": "class",
            "names": [str(c) for c in estimator.classes_]}  # fmt: skip
    return write_bundle(workdir, SklearnLoadedModel(estimator, meta), config, fmt)


def bundle_for(case: str, workdir: Path, fmt: str) -> Path:
    if case == "image":
        return image_bundle(workdir, fmt)
    if case == "detector":
        return detector_bundle(workdir, fmt)
    return table_bundle(workdir, case, fmt)


# -- TypeScript ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def node_workspace(tmp_path_factory) -> Path:
    """One install of the devkit's packages; every TypeScript bundle is placed below it and resolves them from there."""
    bun = need("bun")
    root = tmp_path_factory.mktemp("typescript")
    (root / "package.json").write_text(json.dumps({"name": "client-check", "private": True, "type": "module"}))
    run([bun, "add", *NODE_PACKAGES], root)
    return root


@pytest.mark.parametrize("case", ["image", "detector", *SKLEARN_MODELS])
def test_typescript_client(node_workspace, tmp_path, case):
    built = bundle_for(case, tmp_path, "typescript_devkit")
    bundle = node_workspace / case
    shutil.copytree(built, bundle, dirs_exist_ok=True)
    assert_verified(run([need("bun"), "verify.ts"], bundle))


# -- C# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["image", "detector", *SKLEARN_MODELS])
def test_csharp_client(tmp_path, case):
    dotnet = need("dotnet")
    bundle = bundle_for(case, tmp_path, "csharp_devkit")
    packages = re.findall(r"add package (\S+) --version (\S+)", CSharpDevkit.readme_info["dependencies"])
    references = "\n".join(
        f'    <PackageReference Include="{escape(name)}" Version="{escape(version)}" />' for name, version in packages
    )
    # The client reads its files beside the built program, as a published app would.
    files = "model.onnx;preprocessing.json;expected.json;sample/**"
    (bundle / "App.csproj").write_text(
        f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework>
  <ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup>
  <ItemGroup>
{references}
  </ItemGroup>
  <ItemGroup><None Update="{files}" CopyToOutputDirectory="PreserveNewest" /></ItemGroup>
</Project>
""",
        encoding="utf-8",
    )
    run([dotnet, "build", "-c", "Release", "-nologo", "-o", "out"], bundle)
    assert_verified(run([dotnet, str(bundle / "out" / "App.dll"), "verify"], bundle))


# -- Java ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def java_libraries(tmp_path_factory) -> Path:
    """The devkit's documented Maven dependencies, with what they depend on."""
    mvn = need("mvn")
    root = tmp_path_factory.mktemp("java")
    coordinates = re.findall(r'implementation\("([^"]+)"\)', JavaDevkit.readme_info["dependencies"])
    dependencies = "\n".join(
        "<dependency><groupId>{}</groupId><artifactId>{}</artifactId><version>{}</version></dependency>".format(
            *map(escape, c.split(":"))
        )
        for c in coordinates
    )
    (root / "pom.xml").write_text(
        f"""<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>
<groupId>check</groupId><artifactId>client-check</artifactId><version>1</version>
<dependencies>
{dependencies}
</dependencies></project>
""",
        encoding="utf-8",
    )
    run([mvn, "-q", "-B", "dependency:copy-dependencies", "-DoutputDirectory=lib"], root)
    return root / "lib"


@pytest.mark.parametrize("case", ["image", "detector", *SKLEARN_MODELS])
def test_java_client(java_libraries, tmp_path, case):
    javac, java = need("javac"), need("java")
    bundle = bundle_for(case, tmp_path, "java_devkit")
    classpath = os.pathsep.join(["out", str(java_libraries / "*")])
    sources = sorted(p.name for p in bundle.glob("*.java"))
    run([javac, "-encoding", "UTF-8", "-cp", classpath, "-d", "out", *sources], bundle)
    assert_verified(run([java, "-cp", classpath, "Main", "verify"], bundle))


# -- Flutter ------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["image", "detector"])
def test_flutter_app_analyzes(tmp_path, case):
    """Static analysis only: the app's ONNX session needs a device or desktop build, which CI does not make."""
    flutter = need("flutter")
    bundle = bundle_for(case, tmp_path, "flutter_app")
    run([flutter, "pub", "get"], bundle)
    run([flutter, "analyze"], bundle)


# -- PWA ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["image", "detector", *SKLEARN_MODELS])
def test_pwa_bundle_for_the_browser(tmp_path, case):
    """Writes the bundle for web/e2e/pwa-bundle.spec.ts, which opens it and runs its built-in self-check."""
    target = os.environ.get("CLIENT_BUNDLES_DIR")
    if not target:
        pytest.skip("set CLIENT_BUNDLES_DIR to write PWA bundles for the browser test")
    built = bundle_for(case, tmp_path, "pwa_app")
    shutil.copytree(built, Path(target) / f"pwa-{case}", dirs_exist_ok=True)
    assert (Path(target) / f"pwa-{case}" / "index.html").is_file()
