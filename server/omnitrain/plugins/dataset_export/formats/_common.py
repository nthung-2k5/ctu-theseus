"""Pieces the dataset export formats share."""

import csv
import io
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.boxes import parse_boxes
from omnitrain.domain.dataset_export import file_extension, member_compression, split_s3_uri
from omnitrain.plugins.dataset_export.base import DatasetExportContext

# Folder names the common tools expect, where they differ from the platform's split names.
SHORT_SPLITS = {"train": "train", "validation": "val", "test": "test"}


def item_id(ctx: DatasetExportContext, row: dict[str, Any]) -> str:
    return str(row[ctx.column("item_id")])


def label_column(ctx: DatasetExportContext) -> str | None:
    """The ground-truth column: a class or value, a list of boxes, or a text answer. None for a task without one."""
    for kind in ("label", "boxes", "text_sequence_label"):
        if name := ctx.column(kind):
            return name
    return None


def data_columns(ctx: DatasetExportContext) -> list[str]:
    """The columns a user's data lives in: everything but the platform's split and id bookkeeping."""
    return [c.name for c in ctx.columns if c.kind not in ("split", "split_index", "item_id")]


def with_files(ctx: DatasetExportContext, rows: Sequence[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], str, Path]]:
    """Each row with its file: (row, `{item_id}{ext}`, local path). The path is valid until the next one is asked
    for. Rows whose file cell is empty are left out."""
    column = ctx.column("storage_uri")
    usable = [r for r in rows if isinstance(r.get(column), str)]
    for row, path in zip(usable, ctx.files([r[column] for r in usable]), strict=True):
        key = split_s3_uri(row[column])[1]
        yield row, f"{item_id(ctx, row)}{file_extension(key)}", path


def file_member(zip_path: str, source: Path) -> ZipMember:
    return ZipMember(zip_path, source, compress=member_compression(zip_path))


def text_member(path: str, text: str) -> ZipMember:
    return ZipMember(path, text.encode("utf-8"))


def csv_text(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if row.get(c) is None else row[c] for c in columns])
    return out.getvalue()


def jsonl_text(rows: Sequence[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def boxes_of(cell: Any, index: dict[str, int]) -> list[dict[str, Any]] | None:
    """An item's boxes from its snapshot cell, or None when it is unlabelled or names a class the snapshot does not
    list (which would be a different image than the one labelled)."""
    boxes = parse_boxes(cell)
    if boxes is None or any(b["label"] not in index for b in boxes):
        return None
    return boxes


def skipped_note(count: int, what: str) -> str:
    return f"\n{count} {what} left out.\n" if count else ""
