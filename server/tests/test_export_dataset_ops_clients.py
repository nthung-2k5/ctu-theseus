"""The dataset preprocessing of every non-Python client, run for real against the platform's.

Each client ships its ops in one file with no third-party dependency. A small harness (`tests/client_harness/`) runs
that file with the language's own toolchain on a list of cases, and the results are compared with what the platform's
replay does to the same inputs: pixels, samples and characters. A language whose toolchain is not installed is
skipped.
"""

import base64
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from omnitrain.plugins.augmentation import media
from omnitrain.plugins.preprocessing.config import PreprocessingConfig
from omnitrain.plugins.preprocessing.pipeline import build_plan, replay_ops, replay_recipe_of
from omnitrain.plugins.preprocessing.replay import replay_file, replay_record, replay_text

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "client_harness"
TEMPLATES = HERE.parent / "omnitrain" / "plugins" / "export" / "templates"
TRAIN_ROWS = [
    {"age": 10, "pay": 100.0, "flat": 5, "city": "hue"},
    {"age": 31, "pay": 340.5, "flat": 5, "city": "can tho"},
    {"age": 55, "pay": None, "flat": 5, "city": "hue"},
]


def recipe(*ops, samples=()):
    config = PreprocessingConfig.model_validate({"ops": [{"id": i, "params": p} for i, p in ops]})
    return json.loads(json.dumps(replay_recipe_of(build_plan(config, list(samples)))))


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# -- Cases and what the platform answers ---------------------------------------------------------

IMAGE_OPS = [
    [("image_resize", {"width": 21, "height": 13})],
    [("image_resize", {"width": 97, "height": 81})],
    [("image_resize", {"width": 53, "height": 20})],  # only one side changes
    [("image_resize", {"width": 40, "height": 40, "mode": "fit"})],
    [("image_resize", {"width": 17, "height": 90, "mode": "fit"})],
    [("image_grayscale", {})],
    [("image_grayscale", {}), ("image_resize", {"width": 96, "height": 64, "mode": "fit"})],
]
AUDIO_OPS = [
    [("audio_to_mono", {})],
    [("audio_resample", {"sampleRateHz": 5000})],
    [("audio_to_mono", {}), ("audio_resample", {"sampleRateHz": 22050})],
    [("audio_resample", {"sampleRateHz": 8000})],  # already at that rate
]
TEXTS = [
    "  Hello\tWORLD \n\n again ",
    "Tiếng Việt ĐẸP quá",
    "İSTANBUL ΟΔΟΣ ΣΟΦΙΑ ẞ",
    "no break space　here\u001cfile\u0085next line﻿bom",
    "",
]
ROWS = [
    {"age": 20, "pay": 200.25, "flat": 9, "city": "hue"},
    {"age": "20", "pay": "not a number", "flat": "5", "city": "7"},
    {"age": True, "pay": None, "flat": "-1.5e1", "extra": 3},
]


def exif_file(pixels: np.ndarray, orientation: int, fmt: str) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=fmt, exif=exif.tobytes(), **({"quality": 95} if fmt == "JPEG" else {}))
    return buffer.getvalue()


def exif_cases():
    """A picture's EXIF orientation, read from the file and applied to its decoded pixels, against Pillow's
    exif_transpose. The client is handed Pillow's decoding of the file, so only the orientation is compared."""
    out = []
    pixels = np.random.default_rng(4).integers(0, 255, (5, 7, 3), dtype=np.uint8)
    files = [(o, exif_file(pixels, o, "JPEG")) for o in range(1, 9)] + [(6, exif_file(pixels, 6, "PNG"))]
    plain = io.BytesIO()
    Image.fromarray(pixels).save(plain, format="JPEG")
    files.append((1, plain.getvalue()))
    for orientation, data in files:
        decoded = Image.open(io.BytesIO(data)).convert("RGB")
        expected = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
        request = {"kind": "exif", "file": b64(data), "width": decoded.width, "height": decoded.height,
                   "data": b64(np.asarray(decoded).tobytes())}  # fmt: skip

        def check_exif(answer, expected=expected, orientation=orientation):
            assert (answer["height"], answer["width"]) == expected.shape[:2], orientation
            actual = np.frombuffer(base64.b64decode(answer["data"]), np.uint8).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected, err_msg=f"orientation {orientation}")

        out.append((request, check_exif))
    return out


def cases(*, tabular: bool, exif: bool = False):
    """(request for the harness, a function that checks its answer)."""
    out = exif_cases() if exif else []
    pixels = np.random.default_rng(1).integers(0, 255, (37, 53, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    for ops in IMAGE_OPS:
        stored = recipe(*ops)
        served, _ = replay_file(replay_ops(stored), "vision", buffer.getvalue(), ".png")
        expected = np.asarray(Image.open(io.BytesIO(served)).convert("RGB"))
        request = {"kind": "image", "ops": stored["ops"], "width": 53, "height": 37, "data": b64(pixels.tobytes())}

        def check_image(answer, expected=expected, ops=ops):
            assert (answer["height"], answer["width"]) == expected.shape[:2], ops
            actual = np.frombuffer(base64.b64decode(answer["data"]), np.uint8).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected, err_msg=str(ops))

        out.append((request, check_image))

    clip = media.AudioClip(np.random.default_rng(2).uniform(-1.1, 1.1, (2, 4001)).astype(np.float32), 8000)
    original = media.encode_audio(clip).data
    decoded = media.decode_audio(original, ".wav")
    for ops in AUDIO_OPS:
        stored = recipe(*ops)
        served, _ = replay_file(replay_ops(stored), "audio", original, ".wav")
        expected_clip = media.decode_audio(served, ".wav")
        request = {
            "kind": "audio",
            "ops": stored["ops"],
            "rate": decoded.sample_rate,
            "channels": [b64(c.astype("<f4").tobytes()) for c in decoded.samples],
        }

        def check_audio(answer, expected=expected_clip, ops=ops):
            assert answer["rate"] == expected.sample_rate, ops
            actual = np.stack([np.frombuffer(base64.b64decode(c), "<f4") for c in answer["channels"]])
            assert actual.shape == expected.samples.shape, ops
            np.testing.assert_allclose(actual, expected.samples, atol=1e-6, err_msg=str(ops))

        out.append((request, check_audio))

    text_ops = [[("text_lowercase", {})], [("text_normalize_whitespace", {})]]
    for ops in [*text_ops, [*text_ops[0], *text_ops[1]]]:
        stored = recipe(*ops)
        for text in TEXTS:
            request = {"kind": "text", "ops": stored["ops"], "data": b64(text.encode())}

            expected = replay_text(replay_ops(stored), text)

            def check_text(answer, expected=expected, source=text, ops=ops):
                assert base64.b64decode(answer["data"]).decode() == expected, (source, ops)

            out.append((request, check_text))

    if tabular:
        for op in ("tabular_standardize", "tabular_min_max"):
            stored = recipe((op, {}), samples=TRAIN_ROWS)
            for row in ROWS:
                request = {"kind": "record", "ops": stored["ops"], "record": row}

                expected = replay_record(replay_ops(stored), row)

                def check_record(answer, expected=expected):
                    assert answer["record"] == pytest.approx(expected, rel=1e-12)

                out.append((request, check_record))
    return out


# -- Running a client ----------------------------------------------------------------------------


def run(command, cwd, stdin=None, timeout=600):
    done = subprocess.run(
        command, cwd=cwd, input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=timeout
    )
    assert done.returncode == 0, f"{command}\n{done.stdout}\n{done.stderr}"
    return done.stdout


def need(tool: str) -> str:
    found = shutil.which(tool)
    if found is None:
        if os.environ.get("OMNITRAIN_REQUIRE_TOOLCHAINS") == "1":  # CI: a missing toolchain is a broken job
            pytest.fail(f"{tool} is not installed")
        pytest.skip(f"{tool} is not installed")
    return found


def typescript(tmp: Path):
    bun = need("bun")
    shutil.copy(TEMPLATES / "typescript" / "dataset_ops.ts.tmpl", tmp / "dataset_ops.ts")
    shutil.copy(HARNESS / "harness.ts", tmp)
    return [bun, "harness.ts"]


def check_client(command, cwd, *, tabular: bool, exif: bool = False, line_format=json.dumps, parse=json.loads):
    todo = cases(tabular=tabular, exif=exif)
    stdin = "".join(line_format(request) + "\n" for request, _ in todo)
    answers = [line for line in run(command, cwd, stdin).splitlines() if line.strip()]
    assert len(answers) == len(todo), answers[-3:]
    for answer, (_, check) in zip(answers, todo, strict=True):
        check(parse(answer))


def test_typescript(tmp_path):
    check_client(typescript(tmp_path), tmp_path, tabular=True)


def test_pwa(tmp_path):
    bun = need("bun")
    shutil.copy(TEMPLATES / "pwa" / "dataset_ops.js", tmp_path)
    shutil.copy(HARNESS / "harness.ts", tmp_path)  # the same harness: the app's ops are TypeScript's, in plain JS
    check_client([bun, "harness.ts"], tmp_path, tabular=True)


def test_csharp(tmp_path):
    dotnet = need("dotnet")
    shutil.copy(TEMPLATES / "csharp" / "DatasetOps.cs", tmp_path)
    shutil.copy(HARNESS / "Harness.cs", tmp_path / "Program.cs")
    (tmp_path / "Harness.csproj").write_text(
        """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework>
  <ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup>
</Project>
"""
    )
    run([dotnet, "build", "-c", "Release", "-nologo", "-o", "out"], tmp_path)
    check_client([dotnet, str(tmp_path / "out" / "Harness.dll")], tmp_path, tabular=True)


def java_state(state: dict | None) -> str:
    """A table op's fitted state: `column:a:b` with the column in base64, `|` between columns."""
    return "|".join(f"{b64(column.encode())}:{a!r}:{b!r}" for column, (a, b) in (state or {}).items())


def java_value(value) -> str:
    if value is None:
        return "z"
    if isinstance(value, bool):
        return f"b:{str(value).lower()}"
    if isinstance(value, int | float):
        return f"n:{float(value)!r}"
    return f"s:{b64(value.encode())}"


def java_record(record: dict) -> str:
    return ";".join(f"{b64(key.encode())}>{java_value(value)}" for key, value in record.items())


def java_parse_record(text: str) -> dict:
    out = {}
    for entry in filter(None, text.split(";")):
        key, value = entry.split(">", 1)
        kind, _, body = value.partition(":")
        out[base64.b64decode(key).decode()] = {
            "z": None, "b": body == "true", "n": float(body) if kind == "n" else None,
            "s": base64.b64decode(body).decode() if kind == "s" else None,
        }[kind]  # fmt: skip
    return out


def java_line(request: dict) -> str:
    """The same case without JSON, which the JDK cannot read: tab-separated fields, binary data in base64."""
    if request["kind"] == "exif":
        return "\t".join(["exif", request["file"], str(request["width"]), str(request["height"]), request["data"]])
    ops = ";".join(
        ",".join(
            [op["id"], str(p.get("width", 0)), str(p.get("height", 0)), str(p.get("mode") == "fit").lower(),
             str(p.get("sampleRateHz", 0)), java_state(op.get("state"))]
        )
        for op in request["ops"]
        for p in [op["params"]]
    )  # fmt: skip
    if request["kind"] == "record":
        return "\t".join(["record", ops, java_record(request["record"])])
    if request["kind"] == "image":
        fields = [str(request["width"]), str(request["height"]), request["data"]]
    elif request["kind"] == "audio":
        fields = [str(request["rate"]), *request["channels"]]
    else:
        fields = [request["data"]]
    return "\t".join([request["kind"], ops, *fields])


def java_answer(line: str) -> dict:
    kind, *fields = line.split("\t")
    if kind == "record":
        return {"record": java_parse_record(fields[0] if fields else "")}
    if kind == "image":
        return {"width": int(fields[0]), "height": int(fields[1]), "data": fields[2]}
    if kind == "audio":
        return {"rate": int(fields[0]), "channels": fields[1:]}
    return {"data": fields[0] if fields else ""}


def test_java(tmp_path):
    javac, java = need("javac"), need("java")
    shutil.copy(TEMPLATES / "java" / "DatasetOps.java", tmp_path)
    shutil.copy(HARNESS / "Harness.java", tmp_path)
    run([javac, "-encoding", "UTF-8", "-d", "out", "DatasetOps.java", "Harness.java"], tmp_path)
    check_client(
        [java, "-cp", "out", "Harness"], tmp_path, tabular=True, exif=True, line_format=java_line, parse=java_answer
    )


def test_dart(tmp_path):
    dart = need("dart")
    shutil.copy(TEMPLATES / "flutter" / "lib" / "dataset_ops.dart", tmp_path)
    shutil.copy(HARNESS / "harness.dart", tmp_path)
    check_client([dart, "harness.dart"], tmp_path, tabular=True)


def test_the_typescript_client_refuses_an_op_it_does_not_implement(tmp_path):
    command = typescript(tmp_path)
    unknown = {"kind": "parse", "manifest": {"datasetPreprocessing": {"recipe": "dataset_ops_v1", "ops": [
        {"id": "video_trim", "params": {}}]}}}  # fmt: skip

    answer = json.loads(run(command, tmp_path, json.dumps(unknown) + "\n").strip())

    assert "video_trim" in answer["error"]
