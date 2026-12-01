"""The dataset export formats, each laid out from a small hand-made snapshot with real image files."""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from omnitrain.core import constants as C
from omnitrain.core.zipstream import write_zip
from omnitrain.domain.dataset_export import displayed_image_size, safe_path_segment, unique_segments
from omnitrain.domain.task_registry import ColumnSpec, get_task_descriptor
from omnitrain.plugins.dataset_export.base import DatasetExportContext
from omnitrain.plugins.dataset_export.registry import get_dataset_export_format, list_dataset_export_formats

ID = C.ITEM_ID_COLUMN_NAME
CAT = {"label": "cat", "x": 0.1, "y": 0.2, "w": 0.5, "h": 0.4}


def png_bytes(width: int, height: int, orientation: int | None = None) -> bytes:
    image = Image.new("RGB", (width, height), (10, 20, 30))
    buf = io.BytesIO()
    if orientation is None:
        image.save(buf, "PNG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        image.save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


def fetcher(workdir: Path, objects: dict[str, bytes]):
    """The job's file source, from memory: one file at a time, deleted once the next is asked for."""

    def files(uris):
        previous = None
        for i, uri in enumerate(uris):
            path = workdir / f"{i}-{Path(uri).name}"
            path.write_bytes(objects[uri])
            if previous is not None:
                previous.unlink()
            yield path
            previous = path

    return files


def columns(*specs: tuple[str, str]) -> list[ColumnSpec]:
    return [
        ColumnSpec(name=n, kind=k)
        for n, k in (*specs, ("split", "split"), ("_split_idx", "split_index"), (ID, "item_id"))
    ]


def export(tmp_path, fmt: str, task: str, rows: list[dict], cols, classes=(), objects=None) -> dict[str, bytes]:
    frame = pd.DataFrame(
        [
            {**row, "_split_idx": ["train", "validation", "test"].index(row["split"]), ID: f"id{i}"}
            for i, row in enumerate(rows)
        ]
    )
    ctx = DatasetExportContext(
        task=get_task_descriptor(task),
        frame=frame,
        columns=cols,
        classes=list(classes),
        project_name="Pets",
        version_tag="v1",
        files=fetcher(tmp_path, objects or {}),
    )
    buf = io.BytesIO()
    write_zip(get_dataset_export_format(fmt).build(ctx), buf)
    with zipfile.ZipFile(buf) as zf:
        assert zf.testzip() is None
        return {name: zf.read(name) for name in zf.namelist()}


def image_rows(label: str = "class"):
    uri = "s3://theseus-datasets/pool/p/{}.png".format
    values = ["cat", "dog/puppy", None]
    return [
        {"image_path": uri(i), label: v, "split": s}
        for i, (v, s) in enumerate(zip(values, ["train", "validation", "test"], strict=True))
    ]


IMAGE_COLUMNS = columns(("image_path", "storage_uri"), ("class", "label"))
BOX_COLUMNS = columns(("image_path", "storage_uri"), ("boxes", "boxes"))


def detection_rows():
    uri = "s3://theseus-datasets/pool/p/{}.png".format
    return [
        {"image_path": uri(0), "boxes": json.dumps([CAT]), "split": "train"},
        {"image_path": uri(1), "boxes": "[]", "split": "train"},  # an image with nothing in it
        {"image_path": uri(2), "boxes": None, "split": "validation"},  # unlabelled
        {"image_path": uri(3), "boxes": json.dumps([{**CAT, "label": "dog"}]), "split": "test"},
    ]


def objects_for(rows, data=None):
    return {r["image_path"]: data or png_bytes(200, 100) for r in rows}


# -- The registry ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("image_classification", ["table", "yolo", "huggingface", "raw"]),
        ("object_detection", ["table", "yolo", "coco", "huggingface", "raw"]),
        ("video_classification", ["table", "raw"]),
        ("audio_classification", ["table", "huggingface", "raw"]),
        ("tabular_classification", ["table", "huggingface", "raw"]),
        ("token_classification", ["table", "huggingface", "raw"]),
    ],
)
def test_each_task_is_offered_the_formats_that_suit_it(task, expected):
    assert [f.id for f in list_dataset_export_formats(get_task_descriptor(task))] == expected


def test_class_names_become_safe_unique_folders():
    assert safe_path_segment("a/b: c?") == "a_b_ c_"
    assert safe_path_segment("..") == "unnamed" and safe_path_segment("CON.txt") == "_CON.txt"
    assert unique_segments(["a/b", "a_b", "A_B"]) == {"a/b": "a_b", "a_b": "a_b_2", "A_B": "A_B_3"}


def test_a_rotated_photo_has_its_displayed_size(tmp_path):
    path = tmp_path / "r.jpg"
    path.write_bytes(png_bytes(200, 100, orientation=6))
    assert displayed_image_size(path) == (100, 200)


# -- CSV / JSON Lines --------------------------------------------------------------------------


def test_a_table_of_an_image_task_points_at_files_beside_it(tmp_path):
    rows = image_rows()
    out = export(
        tmp_path, "table", "image_classification", rows, IMAGE_COLUMNS, ["cat", "dog/puppy"], objects_for(rows)
    )
    assert out["train.csv"].decode() == "file,class\nfiles/train/id0.png,cat\n"
    assert out["test.csv"].decode() == "file,class\nfiles/test/id2.png,\n"
    assert json.loads(out["validation.jsonl"]) == {"file": "files/validation/id1.png", "class": "dog/puppy"}
    assert out["files/train/id0.png"] == objects_for(rows)[rows[0]["image_path"]]


def test_a_tabular_table_keeps_the_features_and_the_target(tmp_path):
    cols = columns(("age", "scalar"), ("class", "label"))
    rows = [{"age": 3.5, "class": "cat", "split": "train"}, {"age": None, "class": "dog", "split": "train"}]
    out = export(tmp_path, "table", "tabular_classification", rows, cols)
    assert out["train.csv"].decode() == "age,class\n3.5,cat\n,dog\n"
    assert [json.loads(line)["age"] for line in out["train.jsonl"].decode().splitlines()] == [3.5, None]
    assert not any(name.startswith("files/") for name in out)


def test_boxes_are_a_list_in_json_lines(tmp_path):
    rows = detection_rows()
    out = export(tmp_path, "table", "object_detection", rows, BOX_COLUMNS, ["cat", "dog"], objects_for(rows))
    first = json.loads(out["train.jsonl"].decode().splitlines()[0])
    assert first["boxes"] == [CAT]


# -- YOLO ---------------------------------------------------------------------------------------


def test_yolo_detection_writes_label_files_and_data_yaml(tmp_path):
    rows = detection_rows()
    out = export(tmp_path, "yolo", "object_detection", rows, BOX_COLUMNS, ["cat", "dog"], objects_for(rows))
    assert out["labels/train/id0.txt"].decode() == "0 0.350000 0.400000 0.500000 0.400000"
    assert out["labels/train/id1.txt"] == b""  # nothing in it, which is not the same as unlabelled
    assert out["labels/test/id3.txt"].decode().startswith("1 ")
    assert "images/val/id2.png" not in out and "images/train/id1.png" in out
    config = yaml.safe_load(out["data.yaml"])
    assert (
        config["names"] == {0: "cat", 1: "dog"} and config["val"] == "images/train" and config["test"] == "images/test"
    )
    assert "1 unlabelled images left out" in out["README.md"].decode()


def test_yolo_classification_is_split_then_class_folders(tmp_path):
    rows = image_rows()
    out = export(tmp_path, "yolo", "image_classification", rows, IMAGE_COLUMNS, ["cat", "dog/puppy"], objects_for(rows))
    assert {"train/cat/id0.png", "val/dog_puppy/id1.png"} <= set(out)
    assert not any(name.startswith("test/") for name in out)
    assert "`dog_puppy` is the class `dog/puppy`" in out["README.md"].decode()


# -- COCO ---------------------------------------------------------------------------------------


def test_coco_boxes_are_pixels_of_the_displayed_image(tmp_path):
    rows = detection_rows()
    out = export(tmp_path, "coco", "object_detection", rows, BOX_COLUMNS, ["cat", "dog"], objects_for(rows))
    train = json.loads(out["annotations/instances_train.json"])
    assert train["categories"] == [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
    assert [(i["width"], i["height"]) for i in train["images"]] == [(200, 100), (200, 100)]
    (box,) = train["annotations"]
    assert box["bbox"] == [20.0, 20.0, 100.0, 40.0] and box["area"] == 4000.0 and box["category_id"] == 1
    assert "annotations/instances_val.json" not in out  # its only image is unlabelled
    test = json.loads(out["annotations/instances_test.json"])
    assert test["images"][0]["id"] == 3 and test["annotations"][0]["id"] == 2  # ids are unique across splits


# -- Hugging Face ------------------------------------------------------------------------------


def front_matter(readme: bytes) -> dict:
    return yaml.safe_load(readme.decode().split("---")[1])


def test_an_image_folder_has_a_metadata_csv_per_split(tmp_path):
    rows = image_rows()
    out = export(tmp_path, "huggingface", "image_classification", rows, IMAGE_COLUMNS, ["cat"], objects_for(rows))
    assert out["train/metadata.csv"].decode() == "file_name,label\nid0.png,cat\n"
    assert "train/id0.png" in out
    assert front_matter(out["README.md"])["configs"][0]["data_files"][0] == {"split": "train", "path": "train/**"}


def test_a_detection_image_folder_carries_objects_in_json_lines(tmp_path):
    rows = detection_rows()
    out = export(tmp_path, "huggingface", "object_detection", rows, BOX_COLUMNS, ["cat", "dog"], objects_for(rows))
    train = [json.loads(line) for line in out["train/metadata.jsonl"].decode().splitlines()]
    assert train[0]["objects"] == {"bbox": [[20.0, 20.0, 100.0, 40.0]], "category": [0]}
    assert train[1]["objects"] == {"bbox": [], "category": []}
    assert json.loads(out["validation/metadata.jsonl"])["objects"] is None


def test_a_table_task_is_parquet_per_split(tmp_path):
    cols = columns(("text", "inline_text"), ("class", "label"))
    rows = [{"text": "good", "class": "pos", "split": "train"}, {"text": "bad", "class": "neg", "split": "test"}]
    out = export(tmp_path, "huggingface", "text_classification", rows, cols, ["neg", "pos"])
    frame = pd.read_parquet(io.BytesIO(out["data/train.parquet"]))
    assert frame.to_dict("records") == [{"text": "good", "class": "pos"}]
    assert {f["split"] for f in front_matter(out["README.md"])["configs"][0]["data_files"]} == {"train", "test"}


def test_hugging_face_loads_the_export(tmp_path):
    datasets = pytest.importorskip("datasets")
    rows = image_rows()
    out = export(tmp_path, "huggingface", "image_classification", rows, IMAGE_COLUMNS, ["cat"], objects_for(rows))
    root = tmp_path / "hf"
    for name, data in out.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    loaded = datasets.load_dataset(str(root), cache_dir=str(tmp_path / "cache"))
    assert loaded["train"][0]["label"] == "cat" and loaded["train"][0]["image"].size == (200, 100)


# -- Raw ----------------------------------------------------------------------------------------


def test_the_raw_snapshot_points_at_its_files_by_relative_path(tmp_path):
    rows = image_rows()
    out = export(tmp_path, "raw", "image_classification", rows, IMAGE_COLUMNS, ["cat"], objects_for(rows))
    frame = pd.read_parquet(io.BytesIO(out["dataset.parquet"]))
    assert list(frame["image_path"]) == ["files/train/id0.png", "files/validation/id1.png", "files/test/id2.png"]
    assert list(frame[ID]) == ["id0", "id1", "id2"] and set(out) >= set(frame["image_path"])
    manifest = json.loads(out["manifest.json"])
    assert manifest["itemCount"] == 3 and manifest["columns"][0] == {"name": "image_path", "kind": "storage_uri"}
