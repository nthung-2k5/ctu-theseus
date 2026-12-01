"""A layout `datasets.load_dataset(folder)` reads: image and audio folders with a metadata file, or Parquet per split
for text and tables."""

import io
from collections.abc import Iterator
from typing import Any

import pandas as pd
import yaml

from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.boxes import coco_bbox
from omnitrain.domain.dataset_export import displayed_image_size
from omnitrain.domain.task_registry import TaskDescriptor
from omnitrain.plugins.dataset_export.base import DatasetExportContext, DatasetExportFormat
from omnitrain.plugins.dataset_export.formats._common import (
    boxes_of,
    csv_text,
    data_columns,
    file_member,
    jsonl_text,
    label_column,
    text_member,
    with_files,
)

# Video is left out: `datasets` has no folder builder for it that works without extra decoding libraries.
_FOLDER_MODALITIES = ("vision", "audio")
_TABLE_MODALITIES = ("text", "tabular")


class HuggingFaceExport(DatasetExportFormat):
    id = "huggingface"
    label = "Hugging Face datasets"
    description = (
        "Loads with datasets.load_dataset: image or audio folders with metadata, or Parquet for text and tables."
    )
    order = 40

    @classmethod
    def supports(cls, task: TaskDescriptor) -> bool:
        return task.modality in (*_FOLDER_MODALITIES, *_TABLE_MODALITIES) and bool(task.columns)

    @classmethod
    def build(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        if ctx.task.modality in _FOLDER_MODALITIES and ctx.column("storage_uri"):
            yield from cls._folders(ctx)
        else:
            yield from cls._tables(ctx)

    @classmethod
    def _folders(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        index = {name: i for i, name in enumerate(ctx.classes)}
        column = label_column(ctx)
        detection = ctx.column("boxes") is not None
        splits = ctx.splits()
        for split in splits:
            metadata: list[dict[str, Any]] = []
            for row, name, path in with_files(ctx, ctx.records(split)):
                entry: dict[str, Any] = {"file_name": name}
                if detection:
                    boxes = boxes_of(row.get(column), index)
                    if boxes is not None:
                        width, height = displayed_image_size(path)
                        entry["objects"] = {
                            "bbox": [coco_bbox(b, width, height) for b in boxes],
                            "category": [index[b["label"]] for b in boxes],
                        }
                    else:
                        entry["objects"] = None
                elif column:
                    entry["label"] = row.get(column)
                yield file_member(f"{split}/{name}", path)
                metadata.append(entry)
            if detection:  # nested lists do not fit a CSV
                yield text_member(f"{split}/metadata.jsonl", jsonl_text(metadata))
            else:
                columns = ["file_name", *(["label"] if column else [])]
                yield text_member(f"{split}/metadata.csv", csv_text(metadata, columns))
        data_files = [{"split": split, "path": f"{split}/**"} for split in splits]
        yield text_member("README.md", cls._readme(ctx, data_files))

    @classmethod
    def _tables(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        columns = data_columns(ctx)
        splits = ctx.splits()
        for split in splits:
            frame = pd.DataFrame(ctx.records(split), columns=columns)
            buf = io.BytesIO()
            frame.to_parquet(buf, index=False)
            yield ZipMember(f"data/{split}.parquet", buf.getvalue(), compress=False)
        data_files = [{"split": split, "path": f"data/{split}.parquet"} for split in splits]
        yield text_member("README.md", cls._readme(ctx, data_files))

    @staticmethod
    def _readme(ctx: DatasetExportContext, data_files: list[dict[str, str]]) -> str:
        front = yaml.safe_dump(
            {"configs": [{"config_name": "default", "data_files": data_files}]}, sort_keys=False, allow_unicode=True
        )
        detection = ctx.column("boxes") is not None
        classes = ""
        if ctx.classes:
            listed = "\n".join(f"{i}. `{name}`" for i, name in enumerate(ctx.classes))
            what = "`objects.category` is an index into these" if detection else "the label is the class name"
            classes = f"\n## Classes\n\n{what}:\n\n{listed}\n"
        boxes = (
            "\n`objects.bbox` is `[x, y, width, height]` in pixels of the image as displayed. A null `objects` is an "
            "unlabelled image; an empty list is an image with nothing in it.\n"
            if detection
            else ""
        )
        return (
            f"---\n{front}---\n\n# {ctx.project_name} ({ctx.version_tag})\n\nTask: {ctx.task.label}.\n\n"
            '```python\nfrom datasets import load_dataset\n\ndataset = load_dataset("path/to/this/folder")\n```\n'
            f"{boxes}{classes}"
        )
