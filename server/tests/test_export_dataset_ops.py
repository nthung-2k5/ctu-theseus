"""The generated Python client repeats the snapshot's preprocessing exactly as the platform does.

Each test runs the same raw input through the platform's replay (`plugins/preprocessing/replay.py`, itself checked
against the snapshot build in test_preprocessing_replay.py) and through the shipped client's own implementation.
"""

import io
import json
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from omnitrain.plugins.augmentation import media
from omnitrain.plugins.export.bundle import GoldenSample, assemble_files, to_bundle_local
from omnitrain.plugins.preprocessing.config import PreprocessingConfig
from omnitrain.plugins.preprocessing.pipeline import build_plan, replay_ops, replay_recipe_of
from omnitrain.plugins.preprocessing.registry import list_preprocessing
from omnitrain.plugins.preprocessing.replay import replay_file, replay_record, replay_text

TEMPLATE = Path(__file__).resolve().parents[1] / "omnitrain/plugins/export/templates/python/omnitrain_client.py"


@pytest.fixture(scope="module")
def client():
    """The client module, executed from its template source (an import would leave a __pycache__ among them)."""
    module = types.ModuleType("omnitrain_client_dataset_ops")
    module.__file__ = str(TEMPLATE)
    exec(compile(TEMPLATE.read_text(encoding="utf-8"), module.__file__, "exec"), module.__dict__)  # noqa: S102
    return module


def recipe(*ops, samples=()):
    config = PreprocessingConfig.model_validate({"ops": [{"id": i, "params": p} for i, p in ops]})
    return json.loads(json.dumps(replay_recipe_of(build_plan(config, list(samples)))))


def test_the_client_implements_every_installed_op(client):
    assert client._DATASET_OPS == {op.id for op in list_preprocessing(include_disabled=True)}


def test_the_client_refuses_what_it_does_not_implement(client):
    with pytest.raises(NotImplementedError, match="recipe"):
        client._dataset_ops({"datasetPreprocessing": {"recipe": "dataset_ops_v2", "ops": []}})
    with pytest.raises(NotImplementedError, match="image_sharpen"):
        unknown = {"recipe": "dataset_ops_v1", "ops": [{"id": "image_sharpen", "params": {}}]}
        client._dataset_ops({"datasetPreprocessing": unknown})
    assert client._dataset_ops({}) == []


# -- Images ------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
@pytest.mark.parametrize(
    "ops",
    [
        [("image_resize", {"width": 21, "height": 13})],
        [("image_resize", {"width": 40, "height": 40, "mode": "fit"})],
        [("image_grayscale", {})],
        [("image_grayscale", {}), ("image_resize", {"width": 96, "height": 64, "mode": "fit"})],
    ],
)
def test_images_come_out_pixel_for_pixel(client, tmp_path, suffix, ops):
    pixels = np.random.default_rng(1).integers(0, 255, (37, 53, 3), dtype=np.uint8)
    path = tmp_path / f"in{suffix}"
    Image.fromarray(pixels).save(path)
    stored = recipe(*ops)

    served, _ = replay_file(replay_ops(stored), "vision", path.read_bytes(), suffix)
    mine = client._replay_image(path, stored["ops"])

    np.testing.assert_array_equal(
        np.asarray(mine.convert("RGB")), np.asarray(Image.open(io.BytesIO(served)).convert("RGB"))
    )


def test_a_rotated_palette_image_is_oriented_and_flattened_first(client, tmp_path):
    image = Image.fromarray(np.arange(60, dtype=np.uint8).reshape(6, 10)).convert("P")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    path = tmp_path / "in.png"
    image.save(path, exif=exif)
    stored = recipe(("image_resize", {"width": 8, "height": 12}))

    served, _ = replay_file(replay_ops(stored), "vision", path.read_bytes(), ".png")

    np.testing.assert_array_equal(
        np.asarray(client._replay_image(path, stored["ops"]).convert("RGB")),
        np.asarray(Image.open(io.BytesIO(served)).convert("RGB")),
    )


# -- Audio -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ops",
    [
        [("audio_to_mono", {})],
        [("audio_resample", {"sampleRateHz": 5000})],
        [("audio_to_mono", {}), ("audio_resample", {"sampleRateHz": 22050})],
    ],
)
def test_audio_comes_out_sample_for_sample(client, tmp_path, ops):
    rng = np.random.default_rng(2)
    clip = media.AudioClip(rng.uniform(-1.1, 1.1, (2, 4001)).astype(np.float32), 8000)
    original = media.encode_audio(clip).data
    path = tmp_path / "in.wav"
    path.write_bytes(original)
    stored = recipe(*ops)

    served, _ = replay_file(replay_ops(stored), "audio", original, ".wav")
    expected = media.decode_audio(served, ".wav")
    samples, rate = client._replay_audio(*client._decode_audio(path), stored["ops"])

    assert rate == expected.sample_rate and samples.shape == expected.samples.shape
    np.testing.assert_allclose(samples, expected.samples, atol=1e-6)


# -- Video -------------------------------------------------------------------------------------


def frames_of(path) -> np.ndarray:
    return media.decode_video(Path(path).read_bytes(), Path(path).suffix).frames


@pytest.mark.parametrize(
    "ops",
    [
        [("video_resize", {"shortEdge": 48})],
        [("video_resample_fps", {"targetFps": 5}), ("video_trim", {"maxSeconds": 1.0, "keep": "middle"})],
    ],
)
def test_video_comes_out_frame_for_frame(client, tmp_path, ops):
    frames = np.stack([np.full((64, 96, 3), 8 * i, dtype=np.uint8) for i in range(30)])
    original = media.encode_video(media.VideoClip(frames, 10.0)).data
    path = tmp_path / "in.webm"
    path.write_bytes(original)
    stored = recipe(*ops)

    served, ext = replay_file(replay_ops(stored), "video", original, ".webm")
    expected = tmp_path / f"served{ext}"
    expected.write_bytes(served)
    out = tmp_path / "out"
    out.mkdir()
    mine = client._replay_video(path, stored["ops"], str(out))

    np.testing.assert_array_equal(frames_of(mine), frames_of(expected))


def test_a_video_the_ops_leave_alone_is_not_re_encoded(client, tmp_path):
    path = tmp_path / "in.webm"
    path.write_bytes(media.encode_video(media.VideoClip(np.zeros((5, 64, 64, 3), np.uint8), 10.0)).data)
    stored = recipe(("video_resample_fps", {"targetFps": 30}), ("video_trim", {"maxSeconds": 10.0}))

    assert client._replay_video(path, stored["ops"], str(tmp_path)) == path
    assert cv2.VideoCapture(str(path)).isOpened()


# -- Text and tables ---------------------------------------------------------------------------

TEXTS = [
    "  Hello\tWORLD \n\n again ",
    "Tiếng Việt ĐẸP quá",
    "İSTANBUL ΟΔΟΣ ẞ",
    "no break space　here\u001cfile\u0085next",
    "",
]


@pytest.mark.parametrize("text", TEXTS)
def test_text_comes_out_character_for_character(client, text):
    stored = recipe(("text_lowercase", {}), ("text_normalize_whitespace", {}))

    assert client._replay_text(text, stored["ops"]) == replay_text(replay_ops(stored), text)


TRAIN_ROWS = [
    {"age": 10, "pay": 100.0, "flat": 5, "city": "hue"},
    {"age": 31, "pay": 340.5, "flat": 5, "city": "can tho"},
    {"age": 55, "pay": None, "flat": 5, "city": "hue"},
]


@pytest.mark.parametrize("op", ["tabular_standardize", "tabular_min_max"])
@pytest.mark.parametrize(
    "row",
    [
        {"age": 20, "pay": 200.25, "flat": 9, "city": "hue"},
        {"age": "20", "pay": "not a number", "flat": "5", "city": "7"},
        {"age": True, "pay": float("nan"), "flat": None, "extra": 3},
        {"age": np.int64(20), "pay": np.float64(1.5), "flat": "inf", "city": ""},
    ],
)
def test_rows_come_out_value_for_value(client, op, row):
    stored = recipe((op, {}), samples=TRAIN_ROWS)

    mine = client._replay_record(row, stored["ops"])
    expected = replay_record(replay_ops(stored), row)

    assert mine.keys() == expected.keys()
    for key in mine:
        assert (mine[key] != mine[key] and expected[key] != expected[key]) or mine[key] == expected[key], key


# -- A whole bundle ----------------------------------------------------------------------------


def sum_model(path: Path) -> bytes:
    """A two-column "regressor" whose output is a - b, one input tensor per column as an exported table model has."""
    nodes = [helper.make_node("Sub", ["a", "b"], ["y"])]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [None]) for n in ("a", "b")],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
        [numpy_helper.from_array(np.zeros(1, np.float32), "unused")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path.read_bytes()


def test_a_bundle_verifies_a_raw_sample_through_the_dataset_preprocessing(tmp_path):
    stored = recipe(("tabular_standardize", {}), samples=[{"a": 0.0, "b": 10.0}, {"a": 20.0, "b": 30.0}])
    raw = {"a": 40.0, "b": 20.0}  # scaled to a=3, b=0: unscaled, the model would answer 20
    manifest = {
        "schemaVersion": 1,
        "runId": "r",
        "inputs": [{"name": n, "type": "number", "column": n} for n in ("a", "b")],
        "outputs": [{"name": "y", "type": "number", "column": "y"}],
        "datasetPreprocessing": stored,
    }
    expected = {"outputColumn": "y", "outputType": "regression", "predictions": {"value": 3.0}}
    files = assemble_files(
        run_name="run",
        task_label="Tabular regression",
        format_id="python_devkit",
        model_bytes=sum_model(tmp_path / "m.onnx"),
        preprocessing=manifest,
        golden=GoldenSample(to_bundle_local(expected, "input.json"), "input.json", json.dumps(raw).encode()),
    )
    bundle = tmp_path / "bundle"
    for f in files:
        (bundle / f.path).parent.mkdir(parents=True, exist_ok=True)
        (bundle / f.path).write_bytes(f.data)

    def verify():
        return subprocess.run([sys.executable, "verify.py"], cwd=bundle, capture_output=True, text=True, timeout=120)

    passed = verify()
    assert passed.returncode == 0, passed.stdout + passed.stderr
    # Negative control: without the block the client must disagree, or the check above proves nothing.
    del manifest["datasetPreprocessing"]
    (bundle / "preprocessing.json").write_text(json.dumps(manifest))
    assert verify().returncode == 1
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    assert "Dataset preprocessing" in readme and "tabular_standardize" in readme
