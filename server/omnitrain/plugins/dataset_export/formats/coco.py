"""COCO object detection: images per split and one `instances_{split}.json` each, boxes in pixels."""

import json
from collections.abc import Iterator
from typing import Any

from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.boxes import coco_bbox
from omnitrain.domain.dataset_export import displayed_image_size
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


class CocoExport(DatasetExportFormat):
    id = "coco"
    label = "COCO"
    description = "COCO detection JSON with pixel boxes, one annotation file and image folder per split."
    order = 30

    @classmethod
    def supports(cls, task: TaskDescriptor) -> bool:
        return task.modality == "vision" and task.annotation.type == "bounding_box" and bool(task.columns)

    @classmethod
    def build(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        # COCO category ids start at 1, in the snapshot's class order.
        index = {name: i + 1 for i, name in enumerate(ctx.classes)}
        categories = [{"id": i, "name": name} for name, i in index.items()]
        column = label_column(ctx)
        skipped = 0
        next_image = next_box = 1
        for split in ctx.splits():
            rows = ctx.records(split)
            labelled = [r for r in rows if boxes_of(r.get(column), index) is not None]
            # An unlabelled image is left out: COCO has no way to tell it from one with no objects.
            skipped += len(rows) - len(labelled)
            if not labelled:
                continue
            short = SHORT_SPLITS[split]
            images: list[dict[str, Any]] = []
            annotations: list[dict[str, Any]] = []
            for row, name, path in with_files(ctx, labelled):
                width, height = displayed_image_size(path)
                yield file_member(f"images/{short}/{name}", path)
                images.append({"id": next_image, "file_name": name, "width": width, "height": height})
                for box in boxes_of(row[column], index):
                    bbox = coco_bbox(box, width, height)
                    annotations.append(
                        {
                            "id": next_box,
                            "image_id": next_image,
                            "category_id": index[box["label"]],
                            "bbox": bbox,
                            "area": round(bbox[2] * bbox[3], 2),
                            "iscrowd": 0,
                        }
                    )
                    next_box += 1
                next_image += 1
            document = {"images": images, "annotations": annotations, "categories": categories}
            yield text_member(f"annotations/instances_{short}.json", json.dumps(document, ensure_ascii=False))
        yield text_member(
            "README.md",
            f"# {ctx.project_name} ({ctx.version_tag})\n\nCOCO detection dataset: `images/{{split}}/` and "
            "`annotations/instances_{split}.json`. Boxes are `[x, y, width, height]` in pixels of the image as "
            f"displayed (its EXIF orientation applied).\n{skipped_note(skipped, 'unlabelled images')}",
        )
