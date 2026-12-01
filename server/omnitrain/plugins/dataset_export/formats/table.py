"""One table per split, as CSV and as JSON Lines: for every task, files included beside the tables."""

from collections.abc import Iterator

from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.boxes import parse_boxes
from omnitrain.plugins.dataset_export.base import DatasetExportContext, DatasetExportFormat
from omnitrain.plugins.dataset_export.formats._common import (
    csv_text,
    data_columns,
    file_member,
    jsonl_text,
    text_member,
    with_files,
)


class TableExport(DatasetExportFormat):
    id = "table"
    label = "CSV / JSON Lines"
    description = "One table per split, as CSV and JSON Lines. Files (images, audio, video) go beside the tables."
    order = 10

    @classmethod
    def build(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        file_column = ctx.column("storage_uri")
        boxes_column = ctx.column("boxes")
        columns = data_columns(ctx)
        if file_column:
            columns = ["file", *(c for c in columns if c != file_column)]
        for split in ctx.splits():
            rows = ctx.records(split)
            table = []
            if file_column:
                for row, name, path in with_files(ctx, rows):
                    table.append({**row, "file": f"files/{split}/{name}"})
                    yield file_member(f"files/{split}/{name}", path)
            else:
                table = rows
            table = [{c: row.get(c) for c in columns} for row in table]
            yield text_member(f"{split}.csv", csv_text(table, columns))
            # In JSON the boxes are a real list rather than the CSV cell's JSON text.
            if boxes_column:
                table = [{**row, boxes_column: parse_boxes(row.get(boxes_column))} for row in table]
            yield text_member(f"{split}.jsonl", jsonl_text(table))
        yield text_member("README.md", cls._readme(ctx, columns))

    @staticmethod
    def _readme(ctx: DatasetExportContext, columns: list[str]) -> str:
        files = (
            "\n`file` is a path inside this archive. " if ctx.column("storage_uri") else "\n"
        ) + "An empty cell means the item is not labelled."
        boxes = (
            "\nBoxes are `{label, x, y, w, h}`: the top-left corner and size as fractions of the displayed image. "
            "`[]` is an image with nothing in it."
            if ctx.column("boxes")
            else ""
        )
        classes = f"\n\nClasses: {', '.join(ctx.classes)}" if ctx.classes else ""
        return (
            f"# {ctx.project_name} ({ctx.version_tag})\n\nTask: {ctx.task.label}. One table per split, "
            f"`{{split}}.csv` and `{{split}}.jsonl`, with the columns {', '.join(f'`{c}`' for c in columns)}."
            f"{files}{boxes}{classes}\n"
        )
