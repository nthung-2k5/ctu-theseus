"""The snapshot as the platform stores it: the Parquet table, its manifest and the files, with the object-store
addresses rewritten to paths inside the archive."""

import io
import json
from collections.abc import Iterator

import pandas as pd

from omnitrain.core.zipstream import ZipMember
from omnitrain.plugins.dataset_export.base import DatasetExportContext, DatasetExportFormat
from omnitrain.plugins.dataset_export.formats._common import file_member, item_id, text_member, with_files


class RawExport(DatasetExportFormat):
    id = "raw"
    label = "Raw snapshot"
    description = "The snapshot's Parquet table and manifest as stored, with its files and relative paths."
    order = 50

    @classmethod
    def build(cls, ctx: DatasetExportContext) -> Iterator[ZipMember]:
        frame = ctx.frame.reset_index(drop=True)
        file_column = ctx.column("storage_uri")
        if file_column:
            relative: dict[str, str] = {}
            split_column = ctx.column("split")
            for row, name, path in with_files(ctx, ctx.records()):
                target = f"files/{row[split_column]}/{name}"
                relative[item_id(ctx, row)] = target
                yield file_member(target, path)
            ids = frame[ctx.column("item_id")].astype(str)
            frame = frame.assign(**{file_column: pd.Series([relative.get(i) for i in ids], dtype=object)})
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False)
        yield ZipMember("dataset.parquet", buf.getvalue(), compress=False)
        manifest = {
            "task": ctx.task.id,
            "projectName": ctx.project_name,
            "versionTag": ctx.version_tag,
            "itemCount": len(frame),
            "classes": ctx.classes,
            "columns": [{"name": c.name, "kind": c.kind} for c in ctx.columns],
        }
        yield text_member("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
