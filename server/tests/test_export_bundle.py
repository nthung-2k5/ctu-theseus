"""Export bundles: per-format file layout, preprocessing decompilation, zip, and assembly end to end."""

import hashlib
import io
import json
import uuid
import zipfile
from pathlib import Path

import pytest
import sqlalchemy as sa

from omnitrain.core.zipstream import ArchiveMember
from omnitrain.db.models import LabelClass, ModelExport, TrainingRun
from omnitrain.jobs import export as export_job
from omnitrain.plugins.backends.pytorch.spec import ImageSpec
from omnitrain.plugins.export import bundle as B
from omnitrain.plugins.export.formats.base import ExportFormat, _registry
from omnitrain.plugins.export.formats.csharp_devkit import CSharpDevkit
from omnitrain.plugins.export.formats.pwa_app import PwaApp
from omnitrain.plugins.export.formats.python_devkit import PythonDevkit
from omnitrain.plugins.export.metadata import extract_preprocessing
from omnitrain.plugins.export.readme import ReadmeVars, app_readme, devkit_readme, model_readme
from omnitrain.plugins.export.registry import get_export_format, list_export_formats
from omnitrain.services import storage
from omnitrain.settings import get_settings

CLASSES = ["dog", "cat"]  # the model's order: deliberately NOT alphabetical
PRE = {
    "schemaVersion": 1,
    "runId": "r1",
    "inputs": [{"name": "image_path", "type": "image", "column": "image_path"}],
    "outputs": [{"name": "class", "type": "category", "column": "class", "classes": CLASSES}],
}
GOLDEN = B.GoldenSample(b'{"schemaVersion": 1}', "input.png", b"png-bytes")


def files(fmt="python_devkit", golden=GOLDEN, pre=PRE, name="Cats vs Dogs"):
    out = B.assemble_files(
        run_name=name, task_label="Image Classification", format_id=fmt,
        model=b"MODEL", preprocessing=pre, golden=golden,
    )  # fmt: skip
    return {f.path: f for f in out}


# -- Pure helpers ----------------------------------------------------------------------------


def test_render_substitutes_known_vars_and_blanks_unknown_ones():
    assert B.render("Hi {{RUN_NAME}} / {{MISSING}} / {{ NOT }}", {"RUN_NAME": "x"}) == "Hi x /  / {{ NOT }}"


@pytest.mark.parametrize(
    ("name", "expected"),
    [("My Model 2", "my_model_2"), ("  --Cats & Dogs!!  ", "cats_dogs"), ("123 run", "app_123_run"),
     ("!!!", "omnitrain_app"), ("", "omnitrain_app"), ("Über", "ber")],
)  # fmt: skip
def test_dart_package_names_are_valid_lowercase_snake_case(name, expected):
    assert B.dart_package_name(name) == expected


def test_sample_file_resolution():
    calls = []

    def download(bucket, key):
        calls.append((bucket, key))
        return b"bytes"

    assert B.resolve_sample_file("s3://theseus-datasets/pool/p/ab/abc.PNG", download) == ("input.PNG", b"bytes")
    assert calls == [("theseus-datasets", "pool/p/ab/abc.PNG")]
    assert B.resolve_sample_file("s3://bucket/noext", download) == ("input", b"bytes")
    assert B.resolve_sample_file("hello world", download) == ("input.txt", b"hello world")
    assert B.resolve_sample_file({"age": 30}, download) == ("input.json", json.dumps({"age": 30}, indent=2).encode())
    assert B.resolve_sample_file(None, download) is None
    assert B.resolve_sample_file("s3://bucketonly", download) is None

    def broken(bucket, key):
        raise OSError("gone")

    assert B.resolve_sample_file("s3://b/k.png", broken) is None  # a missing sample just disables verify


def test_golden_expected_json_is_rewritten_to_bundle_local_paths():
    raw = {"inputColumn": "x", "inputValue": "s3://b/k.png", "outputColumn": "class", "outputType": "category",
           "predictions": {"cat": 0.9}}  # fmt: skip
    out = json.loads(B.to_bundle_local(raw, "input.png"))
    assert out == {"schemaVersion": 1, "sampleFile": "sample/input.png", "outputColumn": "class",
                   "outputType": "category", "predictions": {"cat": 0.9}}  # fmt: skip
    assert "s3://" not in json.dumps(out)  # no internal bucket path leaks into a user-facing bundle


# -- Layout per format -----------------------------------------------------------------------


def test_model_formats_are_just_the_artifact_metadata_labels_and_readme():
    assert set(files("onnx")) == {"model.onnx", "preprocessing.json", "labels.txt", "README.md"}


def test_labels_txt_is_written_in_the_models_index_order_and_only_for_classification():
    assert files("onnx")["labels.txt"].data == b"dog\ncat"
    regression = {**PRE, "outputs": [{"name": "target", "type": "number", "column": "target"}]}
    assert "labels.txt" not in files("onnx", pre=regression)


@pytest.mark.parametrize(
    ("fmt", "client_files", "verify"),
    [
        ("python_devkit", {"omnitrain_client.py", "example.py"}, "verify.py"),
        ("typescript_devkit", {"client.ts", "dataset_ops.ts", "example.ts"}, "verify.ts"),
        ("csharp_devkit", {"OmniTrainClient.cs", "DatasetOps.cs", "Program.cs"}, None),
        ("java_devkit", {"OmniTrainClient.java", "DatasetOps.java", "Main.java"}, None),
    ],
)
def test_devkits_ship_source_only_with_verify_where_supported(fmt, client_files, verify):
    with_golden = set(files(fmt))
    base = {"model.onnx", "preprocessing.json", "labels.txt", "README.md", "expected.json", "sample/input.png"}
    assert with_golden == base | client_files | ({verify} if verify else set())
    without = set(files(fmt, golden=None))
    assert without == {"model.onnx", "preprocessing.json", "labels.txt", "README.md"} | client_files
    # devkits are deliberately source only: never a build or project file
    assert not any(
        p.endswith((".csproj", ".gradle", ".kts", "package.json", "pyproject.toml", "Dockerfile")) for p in with_golden
    )


def test_pwa_places_everything_at_the_root_and_renders_its_templates():
    out = files("pwa_app", golden=GOLDEN)
    assert set(out) == {
        "index.html", "app.js", "dataset_ops.js", "sw.js", "manifest.webmanifest", "icon.svg", "style.css",
        "model.onnx", "preprocessing.json", "labels.txt", "expected.json", "sample/input.png", "README.md",
    }  # fmt: skip
    assert b"Cats vs Dogs" in out["index.html"].data and b"{{" not in out["index.html"].data
    assert b"Cats vs Dogs" in out["manifest.webmanifest"].data and b"{{" not in out["manifest.webmanifest"].data
    json.loads(out["manifest.webmanifest"].data)  # still valid JSON after substitution


def test_pwa_escapes_the_run_name_because_the_page_may_be_served_publicly():
    name = '</title><script>alert("x")</script> & "quotes"'
    out = files("pwa_app", name=name)
    page = out["index.html"].data.decode()
    assert "<script>alert" not in page and "&lt;/title&gt;&lt;script&gt;" in page
    assert json.loads(out["manifest.webmanifest"].data)["name"] == name


def test_flutter_puts_model_files_under_assets_and_uses_a_valid_package_name():
    out = files("flutter_app", name="Cats vs Dogs")
    assert {"assets/model.onnx", "assets/preprocessing.json", "assets/labels.txt", "assets/expected.json",
            "assets/sample/input.png", "pubspec.yaml", "lib/main.dart", "lib/omnitrain_client.dart",
            "lib/dataset_ops.dart",
            "README.md"} == set(out)  # fmt: skip
    assert "model.onnx" not in out  # only reachable if declared as a pubspec asset
    pubspec = out["pubspec.yaml"].data.decode()
    assert "name: cats_vs_dogs" in pubspec and "{{" not in pubspec
    assert "{{" not in out["lib/main.dart"].data.decode()


def test_the_model_artifact_is_stored_uncompressed_and_everything_else_is_deflated():
    out = files("python_devkit")
    assert out["model.onnx"].compress is False
    assert all(f.compress for p, f in out.items() if p != "model.onnx")


def test_a_model_format_never_embeds_a_golden_sample():
    assert "expected.json" not in files("onnx", golden=GOLDEN)


def test_an_unknown_format_is_a_clear_error():
    with pytest.raises(KeyError, match="Unknown export format 'nope'"):
        files("nope")


def test_every_shipped_template_exists_and_is_valid_utf8():
    for path in sorted(p for p in B.TEMPLATES.rglob("*") if p.is_file()):
        assert path.read_text(encoding="utf-8")  # non-empty, decodable
    # The Python devkit's three files and the language-model kit's three.
    assert len(list(B.TEMPLATES.rglob("*.py"))) == 6 and (B.TEMPLATES / "flutter/lib/omnitrain_client.dart").exists()


def test_readme_reflects_the_format_and_whether_a_verify_path_exists():
    def v(verify):
        return ReadmeVars("R", "T", "Some format", "model.onnx", verify)

    dev = devkit_readme(v(True), PythonDevkit.readme_info)
    assert "pip install onnxruntime" in dev and "python verify.py" in dev and "`expected.json`" in dev
    assert "python verify.py" not in devkit_readme(v(False), PythonDevkit.readme_info)
    app = app_readme(v(True), PwaApp.readme_info)
    assert "Progressive Web App" in app and "self-check" in app
    assert "no client code" in model_readme(v(False)) and "`model.onnx`" in model_readme(v(False))
    assert "dotnet add package" in devkit_readme(v(False), CSharpDevkit.readme_info)


# -- Plugin discovery ------------------------------------------------------------------------


def test_the_shipped_formats_are_discovered_grouped_and_ordered():
    listed = [(f.group, f.id) for f in list_export_formats()]
    assert listed == [
        ("Model", "onnx"), ("Model", "hf_model"),
        ("Devkit", "python_devkit"), ("Devkit", "typescript_devkit"), ("Devkit", "csharp_devkit"),
        ("Devkit", "java_devkit"),
        ("App", "pwa_app"), ("App", "flutter_app"),
    ]  # fmt: skip


def test_a_new_format_class_is_picked_up_with_no_other_change():
    class ExtraFormat(ExportFormat):
        id = "test_only_format"
        label = "Test only"
        group = "Experimental"

        @classmethod
        def assemble(cls, ctx):
            ctx.add("hello.txt", "hi")

    try:
        assert get_export_format("test_only_format") is ExtraFormat
        assert list_export_formats()[-1] is ExtraFormat  # unknown groups sort after the built-in ones
        out = B.assemble_files(
            run_name="r", task_label="t", format_id="test_only_format", model=b"m", preprocessing=PRE, golden=None
        )
        assert [f.path for f in out] == ["hello.txt"]
    finally:
        _registry.unregister("test_only_format")


def test_a_duplicate_format_id_fails_loudly_at_import():
    list_export_formats()  # make sure the shipped formats are loaded before defining a clash
    with pytest.raises(ValueError, match="Duplicate export format id 'onnx'"):

        class Clash(ExportFormat):
            id = "onnx"
            label = "Clash"

            @classmethod
            def assemble(cls, ctx):
                pass


def test_a_helper_base_without_an_id_is_not_registered():
    class Helper(ExportFormat):
        label = "Helper"

        @classmethod
        def assemble(cls, ctx):
            pass

    assert Helper not in list_export_formats()


# -- Zip -------------------------------------------------------------------------------------


def test_zip_stores_the_model_deflates_the_rest_and_is_byte_for_byte_reproducible():
    listing = list(files("python_devkit").values())
    first, second = B.make_zip(listing), B.make_zip(listing)
    assert first == second  # a fixed epoch: identical inputs give an identical bundle and checksum
    with zipfile.ZipFile(io.BytesIO(first)) as zf:
        by_name = {i.filename: i for i in zf.infolist()}
        assert by_name["model.onnx"].compress_type == zipfile.ZIP_STORED
        assert by_name["README.md"].compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("model.onnx") == b"MODEL" and zf.read("labels.txt") == b"dog\ncat"
        assert zf.testzip() is None


# -- Preprocessing decompilation -------------------------------------------------------------


def names_json(classes=CLASSES):
    """What the PyTorch backend writes beside a trained image model: the spec and the class order."""
    return {
        **ImageSpec(size=8, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)).to_meta(),
        "task": "classify", "imageColumn": "image_path", "outputName": "class", "names": list(classes),
    }  # fmt: skip


async def test_extract_preprocessing_ignores_the_label_classes_table_entirely(db, make_run, monkeypatch):
    """The wrong-order trap: Postgres sorted the classes alphabetically, the model did not."""
    rid = await make_run(status="succeeded")
    async with db() as s:
        run = (await s.execute(sa.select(TrainingRun).where(TrainingRun.id == rid))).scalar_one()
        run.config = {
            "input_features": [{"name": "text", "type": "text", "column": "text"}],
            "output_features": [{"name": "class", "type": "category", "column": "class"}],
        }
        s.add_all(
            [LabelClass(dataset_id=run.project_id, name="cat"), LabelClass(dataset_id=run.project_id, name="dog")]
        )
        await s.commit()
    meta = names_json()
    monkeypatch.setattr(storage, "list_keys", lambda b, p: [f"{rid}/results/names.json"])
    monkeypatch.setattr(storage, "download_bytes", lambda b, k: json.dumps(meta).encode())
    async with db() as s:
        manifest = await extract_preprocessing(s, rid)
    assert manifest["outputs"][0]["classes"] == ["dog", "cat"]  # not ["cat", "dog"]


# -- Assembly end to end (real DB, fake S3) --------------------------------------------------


@pytest.fixture
def s3(monkeypatch, tmp_path):
    store: dict[tuple[str, str], bytes] = {}

    def download_file(bucket, key, local_path):
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(store[(bucket, key)])
        return local_path

    monkeypatch.setattr(storage, "upload_bytes", lambda b, k, d, content_type=None: store.__setitem__((b, k), d))
    monkeypatch.setattr(
        storage, "upload_file", lambda b, k, p, content_type=None: store.__setitem__((b, k), Path(p).read_bytes())
    )
    monkeypatch.setattr(storage, "download_file", download_file)
    monkeypatch.setattr(storage, "object_size", lambda b, k: len(store[(b, k)]))
    monkeypatch.setattr(storage, "delete_file", lambda b, k: store.pop((b, k), None))
    monkeypatch.setattr(storage, "download_bytes", lambda b, k: store[(b, k)])
    monkeypatch.setattr(get_settings(), "temp_dir", tmp_path / "temp")
    monkeypatch.setattr(storage, "file_exists", lambda b, k: (b, k) in store)
    monkeypatch.setattr(storage, "list_keys", lambda b, p: [k for (bb, k) in store if bb == b and k.startswith(p)])
    return store


async def prepared_export(db, make_export, s3, *, fmt="python_devkit", golden=True, metadata=True):
    export_id, run_id = await make_export(status="assembling", attempt=1, fmt=fmt)
    async with db() as s:
        run = (await s.execute(sa.select(TrainingRun).where(TrainingRun.id == run_id))).scalar_one()
        run.name = "Cats vs Dogs"
        await s.commit()
    s3[("theseus-models", f"{run_id}/model.onnx")] = b"ONNX-BYTES"
    if metadata:
        s3[("theseus-training", f"{run_id}/results/names.json")] = json.dumps(names_json()).encode()
    if golden:
        s3[("theseus-datasets", "pool/p/ab/x.png")] = b"the-real-sample"
        s3[("theseus-models", f"{run_id}/expected.json")] = json.dumps(
            {"inputColumn": "image_path", "inputValue": "s3://theseus-datasets/pool/p/ab/x.png",
             "outputColumn": "class", "outputType": "category", "predictions": {"dog": 0.7, "cat": 0.3}}
        ).encode()  # fmt: skip
    return export_id, run_id


async def row(db, export_id) -> ModelExport:
    async with db() as s:
        return (await s.execute(sa.select(ModelExport).where(ModelExport.id == export_id))).scalar_one()


async def test_build_bundle_produces_a_verified_devkit_zip_and_marks_the_export_ready(db, make_export, s3):
    export_id, run_id = await prepared_export(db, make_export, s3)
    await B.build_bundle(export_id)

    e = await row(db, export_id)
    assert (e.status, e.bundle_key) == ("ready", f"{run_id}/bundles/{export_id}.zip") and e.ready_at is not None
    zipped = s3[("theseus-models", e.bundle_key)]
    assert (
        e.byte_size == len(zipped) and e.checksum == hashlib.sha256(zipped).hexdigest()
    )  # checksum matches what was uploaded

    with zipfile.ZipFile(io.BytesIO(zipped)) as zf:
        assert set(zf.namelist()) == {
            "model.onnx", "preprocessing.json", "labels.txt", "expected.json", "sample/input.png",
            "omnitrain_client.py", "example.py", "verify.py", "README.md",
        }  # fmt: skip
        assert zf.read("model.onnx") == b"ONNX-BYTES" and zf.read("sample/input.png") == b"the-real-sample"
        assert zf.read("labels.txt") == b"dog\ncat"  # the model's index order, from the metadata file
        expected = json.loads(zf.read("expected.json"))
        assert expected["sampleFile"] == "sample/input.png" and expected["predictions"] == {"dog": 0.7, "cat": 0.3}
        resize = json.loads(zf.read("preprocessing.json"))["inputs"][0]["imageSize"]
        assert resize == {"height": 8, "width": 8}
        assert "Cats vs Dogs" in zf.read("README.md").decode()


async def test_a_devkit_without_a_golden_sample_omits_verify_but_still_builds(db, make_export, s3):
    export_id, _ = await prepared_export(db, make_export, s3, golden=False)
    await B.build_bundle(export_id)
    e = await row(db, export_id)
    with zipfile.ZipFile(io.BytesIO(s3[("theseus-models", e.bundle_key)])) as zf:
        names = set(zf.namelist())
    assert e.status == "ready" and "verify.py" not in names and "expected.json" not in names


async def test_a_golden_sample_whose_input_file_vanished_degrades_to_no_verify_instead_of_failing(db, make_export, s3):
    export_id, _ = await prepared_export(db, make_export, s3)
    del s3[("theseus-datasets", "pool/p/ab/x.png")]  # the dataset item was deleted after the export ran
    await B.build_bundle(export_id)
    e = await row(db, export_id)
    with zipfile.ZipFile(io.BytesIO(s3[("theseus-models", e.bundle_key)])) as zf:
        assert e.status == "ready" and "verify.py" not in zf.namelist()


async def test_a_model_format_needs_no_golden_sample_or_client(db, make_export, s3):
    export_id, _ = await prepared_export(db, make_export, s3, fmt="onnx")
    await B.build_bundle(export_id)
    e = await row(db, export_id)
    with zipfile.ZipFile(io.BytesIO(s3[("theseus-models", e.bundle_key)])) as zf:
        assert set(zf.namelist()) == {"model.onnx", "preprocessing.json", "labels.txt", "README.md"}


async def test_build_bundle_records_a_failure_instead_of_raising(db, make_export, s3):
    export_id, run_id = await prepared_export(db, make_export, s3)
    del s3[("theseus-models", f"{run_id}/model.onnx")]  # the converted artifact is missing
    await B.build_bundle(export_id)  # must not raise
    e = await row(db, export_id)
    assert e.status == "failed" and e.failed_message and e.bundle_key is None

    no_meta, _ = await prepared_export(db, make_export, s3, metadata=False)
    await B.build_bundle(no_meta)
    assert "names.json" in (await row(db, no_meta)).failed_message


async def test_a_stale_assembly_result_never_overwrites_a_row_that_moved_on(db, make_export, s3):
    export_id, _ = await prepared_export(db, make_export, s3)
    async with db() as s:  # startup recovery re-queued this export while the zip was being built
        await s.execute(sa.update(ModelExport).where(ModelExport.id == export_id).values(status="pending"))
        await s.commit()
    await B.build_bundle(export_id)
    e = await row(db, export_id)
    assert e.status == "pending" and e.bundle_key is None


async def test_the_whole_export_job_converts_then_assembles_to_ready(db, make_export, s3, monkeypatch):
    """run_export end to end with the real build_bundle (only the GPU conversion is stubbed)."""
    export_id, run_id = await prepared_export(db, make_export, s3)
    del s3[("theseus-models", f"{run_id}/model.onnx")]
    async with db() as sess:
        await sess.execute(sa.update(ModelExport).where(ModelExport.id == export_id).values(status="converting"))
        await sess.commit()

    def fake_convert(run, backend, artifact_id, dataset_key, export, replay=None):
        artifact = backend.artifacts[artifact_id]
        s3[("theseus-models", storage.export_key(run, artifact.filename))] = b"CONVERTED"

    monkeypatch.setattr(export_job, "_convert", fake_convert)
    await export_job.run_export(export_id)

    e = await row(db, export_id)
    assert e.status == "ready"
    with zipfile.ZipFile(io.BytesIO(s3[("theseus-models", e.bundle_key)])) as zf:
        assert zf.read("model.onnx") == b"CONVERTED"


async def test_the_working_files_are_removed_whether_assembly_succeeds_or_fails(db, make_export, s3):
    export_id, run_id = await prepared_export(db, make_export, s3)
    await B.build_bundle(export_id)
    assert (await row(db, export_id)).status == "ready"

    broken, _ = await prepared_export(db, make_export, s3, metadata=False)
    await B.build_bundle(broken)
    assert (await row(db, broken)).status == "failed"

    left = get_settings().temp_dir / B.TEMP_SUBDIR
    assert not any(left.iterdir())


async def test_a_bundle_is_refused_when_the_disk_cannot_hold_it(db, make_export, s3, monkeypatch):
    export_id, _ = await prepared_export(db, make_export, s3)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 5)
    await B.build_bundle(export_id)
    e = await row(db, export_id)
    assert e.status == "failed" and "disk space" in e.failed_message


@pytest.mark.parametrize(("status", "kept"), [("failed", False), ("pending", True), ("ready", True)])
async def test_an_upload_nothing_will_point_at_is_deleted(db, make_export, s3, status, kept):
    """A stale attempt drops its upload only when no other attempt can still own the same key."""
    export_id, run_id = await prepared_export(db, make_export, s3)
    async with db() as s:
        await s.execute(sa.update(ModelExport).where(ModelExport.id == export_id).values(status=status))
        await s.commit()
    await B.build_bundle(export_id)
    assert (("theseus-models", storage.bundle_key(str(run_id), str(export_id))) in s3) is kept


def test_a_language_model_s_files_are_copied_out_of_its_zip_without_being_read(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("model.safetensors", b"W" * 3000)
        zf.writestr("config.json", b"{}")
    pre = {**PRE, "inputs": [], "outputs": [{"name": "completion", "type": "text", "column": "completion"}]}
    out = {
        f.path: f
        for f in B.assemble_files(
            run_name="r", task_label="t", format_id="hf_model", model=archive, preprocessing=pre, golden=None
        )
    }
    weights = out["model/model.safetensors"]
    assert weights.data == ArchiveMember(archive, "model.safetensors") and not weights.compress
    assert out["model/config.json"].compress
    with zipfile.ZipFile(io.BytesIO(B.make_zip(list(out.values())))) as zf:
        assert zf.read("model/model.safetensors") == b"W" * 3000


def test_a_model_file_goes_into_the_bundle_from_disk(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"MODEL")
    out = {
        f.path: f
        for f in B.assemble_files(
            run_name="r", task_label="t", format_id="onnx", model=model, preprocessing=PRE, golden=None
        )
    }
    assert out["model.onnx"].data == model
    with zipfile.ZipFile(io.BytesIO(B.make_zip(list(out.values())))) as zf:
        assert zf.read("model.onnx") == b"MODEL"


def test_export_ids_are_uuids_in_bundle_keys():
    assert storage.bundle_key("run", str(uuid.UUID(int=1))).endswith("00000000-0000-0000-0000-000000000001.zip")
