"""YOLO weights leave the training host as safetensors and are loaded without unpickling anything.

These build real (randomly initialised) Ultralytics networks from the YAML inside the package: no network access
and no training, but torch and ultralytics are imported for real.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from safetensors.torch import load_file, save_file

from omnitrain.plugins.backends.yolo import YoloBackend, runtime, weights
from tests.onnx_checks import assert_old_runtime_onnx

NAMES = ["cat", "dog", "bird"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(runtime, "device", lambda: "cpu")


def trained_checkpoint(tmp_path: Path, architecture: str, kind: str) -> Path:
    """A `.pt` such as a training run leaves behind, with weights that differ from a fresh network's."""
    import torch
    from ultralytics import YOLO

    runtime.configure()
    torch.manual_seed(7)
    yolo = YOLO(f"{architecture}.yaml", task=kind, verbose=False)
    if kind == "classify":
        from ultralytics.nn.tasks import ClassificationModel

        ClassificationModel.reshape_outputs(yolo.model, len(NAMES))
        yolo.model.yaml["nc"] = len(NAMES)
    else:
        from ultralytics.nn.tasks import DetectionModel

        yolo.model = DetectionModel(dict(yolo.model.yaml), nc=len(NAMES), verbose=False)
        yolo.model.args = {"task": "detect", "imgsz": 64}
        yolo.model.task = "detect"
    yolo.model.names = dict(enumerate(NAMES))
    path = tmp_path / "best.pt"
    yolo.save(path)
    return path


def stage(tmp_path: Path, architecture: str, kind: str, checkpoint: Path) -> Path:
    directory = tmp_path / "stage"
    directory.mkdir()
    weights.save_safetensors(str(checkpoint), str(directory / runtime.WEIGHTS_FILENAME))
    meta = {
        "schemaVersion": 1,
        "task": kind,
        "architecture": architecture,
        "imgsz": 64,
        "imageColumn": "image_path",
        "outputName": "class",
        "names": NAMES,
    }
    (directory / runtime.METADATA_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
    return directory


def picture(tmp_path: Path) -> Path:
    pixels = np.random.default_rng(3).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    path = tmp_path / "picture.png"
    Image.fromarray(pixels).save(path)
    return path


def raw_output(yolo, image: Path):
    return yolo.predict([str(image)], imgsz=64, device="cpu", verbose=False, conf=0.001)[0]


@pytest.mark.parametrize(("architecture", "kind"), [("yolo11n-cls", "classify"), ("yolo11n", "detect")])
def test_a_model_loaded_from_safetensors_predicts_exactly_what_the_checkpoint_does(tmp_path, architecture, kind):
    from ultralytics import YOLO

    checkpoint = trained_checkpoint(tmp_path, architecture, kind)
    directory = stage(tmp_path, architecture, kind, checkpoint)
    assert sorted(p.name for p in directory.iterdir()) == ["model.safetensors", "names.json"]

    loaded = YoloBackend.load(str(directory))
    image = picture(tmp_path)
    expected = raw_output(YOLO(str(checkpoint)), image)
    actual = raw_output(loaded.yolo, image)

    assert loaded.output.labels == NAMES
    assert actual.names == dict(enumerate(NAMES))
    if kind == "classify":
        np.testing.assert_allclose(actual.probs.data.numpy(), expected.probs.data.numpy(), atol=1e-6)
    else:
        assert len(actual.boxes) == len(expected.boxes) > 0
        np.testing.assert_allclose(actual.boxes.data.numpy(), expected.boxes.data.numpy(), atol=1e-5)


@pytest.mark.parametrize(("architecture", "kind"), [("yolo11n-cls", "classify"), ("yolo11n", "detect")])
def test_onnx_conversion_of_a_loaded_model_writes_only_inside_the_workdir(tmp_path, monkeypatch, architecture, kind):
    directory = stage(tmp_path, architecture, kind, trained_checkpoint(tmp_path, architecture, kind))
    loaded = YoloBackend.load(str(directory))
    loaded.predict(pd.DataFrame({"image_path": [str(picture(tmp_path))]}))  # serving first fuses the network
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    path = Path(YoloBackend.convert(loaded, "onnx", str(tmp_path / "export")))
    assert_old_runtime_onnx(path)

    assert path.name == "model.onnx" and path.is_file()
    assert list(cwd.iterdir()) == []
    assert sorted(p.name for p in directory.iterdir()) == ["model.safetensors", "names.json"]


def test_an_architecture_outside_the_catalog_is_refused(tmp_path):
    for bad in ("../../evil", "yolo11n.yaml", "torch_safe_load", None, "yolo11n"):  # the last is a detector's
        with pytest.raises(ValueError, match="Unknown YOLO architecture"):
            weights.load_network(tmp_path / "x.safetensors", bad, "classify", NAMES, 64)


def test_a_missing_or_misshapen_tensor_is_an_error_not_random_weights(tmp_path):
    directory = stage(tmp_path, "yolo11n-cls", "classify", trained_checkpoint(tmp_path, "yolo11n-cls", "classify"))
    path = directory / runtime.WEIGHTS_FILENAME
    complete = load_file(str(path))
    # Not just any key: torch forgives a missing batch-norm `num_batches_tracked` counter even when strict.
    first = next(k for k in complete if k.endswith("conv.weight"))

    save_file({k: v for k, v in complete.items() if k != first}, str(path))
    with pytest.raises(RuntimeError, match="Missing key"):
        YoloBackend.load(str(directory))

    save_file({**complete, first: complete[first][:1].contiguous().clone()}, str(path))
    with pytest.raises(RuntimeError, match="size mismatch"):
        YoloBackend.load(str(directory))


def test_a_run_that_only_has_a_pickle_checkpoint_is_never_read(tmp_path):
    (tmp_path / runtime.METADATA_FILENAME).write_text(
        json.dumps({"task": "classify", "imgsz": 64, "names": NAMES, "imageColumn": "i", "outputName": "c"}),
        encoding="utf-8",
    )
    (tmp_path / "best.pt").write_bytes(b"not a checkpoint: reading it would fail differently")

    with pytest.raises(RuntimeError, match="no model.safetensors"):
        YoloBackend.load(str(tmp_path))
