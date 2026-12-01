"""The YOLO folder layouts: images with label files and `data.yaml` for detection, one folder per class for
classification. Both load in Ultralytics and import back into the platform."""

from collections.abc import Iterator
from typing import Any

import yaml

from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.boxes import yolo_lines
from omnitrain.domain.dataset_export import unique_segments
from omnitrain.domain.task_registry import TaskDescriptor
from omnitrain.plugins.dataset_export.base import DatasetExportContext, DatasetExportFormat
from omnitrain.plugins.dataset_export.formats._common import (
    SHORT_SPLITS,
    boxes_of,
    file_member,
    label_column,
    skipped_note,
    text_member,
    with_files,
)


def _is_detection(task: TaskDescriptor) -> bool:
    return task.annotation.type == "bounding_box"


class YoloExport(DatasetExportFormat):
    id = "yolo"
    label = "YOLO"
    description = "Ultralytics YOLO layout: label files and data.yaml for detection, class folders for classification."
    order = 20

    @classmethod
    def supports(cls, task: TaskDescriptor) -> bool:
        if task.modality != "vision" or not task.columns:
            return False
        return _is_detection(task) or (
            task.annotation.type == "classification" and task.annotation.requires_label_classes
        )

    @classmethod
    def build(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        yield from (cls._detection if _is_detection(ctx.task) else cls._classification)(ctx)

    @staticmethod
    def _detection(ctx: DatasetExportContext) -> Iterator[ZipMember]:
        index = {name: i for i, name in enumerate(ctx.classes)}
        column = label_column(ctx)
        skipped = 0
        splits = []
        for split in ctx.splits():
            labelled: list[dict[str, Any]] = []
            for row in ctx.records(split):
                if boxes_of(row.get(column), index) is None:
                    skipped += 1
                else:
                    labelled.append(row)
            if not labelled:
                continue
            short = SHORT_SPLITS[split]
            splits.append(short)
            for row, name, path in with_files(ctx, labelled):
                yield file_member(f"images/{short}/{name}", path)
                # An image with nothing in it has an empty label file, which is what tells it apart from unlabelled.
                lines = yolo_lines(boxes_of(row[column], index), index)
                yield text_member(f"labels/{short}/{name.rsplit('.', 1)[0]}.txt", "\n".join(lines))
        config: dict[str, Any] = {"path": ".", "train": "images/train", "val": "images/val"}
        if "val" not in splits:  # Ultralytics insists on the key
            config["val"] = "images/train"
        if "test" in splits:
            config["test"] = "images/test"
        config["names"] = dict(enumerate(ctx.classes))
        yield text_member("data.yaml", yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        yield text_member(
            "README.md",
            f"# {ctx.project_name} ({ctx.version_tag})\n\nYOLO detection dataset: `images/{{split}}`, "
            "`labels/{split}` (`class cx cy w h`, fractions of the image) and `data.yaml`. An empty label file is an "
            f"image with no objects.\n{skipped_note(skipped, 'unlabelled images')}",
        )

    @staticmethod
    def _classification(ctx: DatasetExportContext) -> Iterator[ZipMember]:
        folders = unique_segments(ctx.classes)
        column = label_column(ctx)
        skipped = 0
        for split in ctx.splits():
            rows = ctx.records(split)
            labelled = [r for r in rows if r.get(column) in folders]
            skipped += len(rows) - len(labelled)
            for row, name, path in with_files(ctx, labelled):
                yield file_member(f"{SHORT_SPLITS[split]}/{folders[row[column]]}/{name}", path)
        renamed = [f"- `{folder}` is the class `{name}`" for name, folder in folders.items() if folder != name]
        yield text_member(
            "README.md",
            f"# {ctx.project_name} ({ctx.version_tag})\n\nImage classification dataset: `{{split}}/{{class}}/`.\n"
            + ("\n" + "\n".join(renamed) + "\n" if renamed else "")
            + skipped_note(skipped, "unlabelled images"),
        )
