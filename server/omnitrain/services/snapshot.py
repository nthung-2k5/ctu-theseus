"""Build a version dataset.parquet and manifest from its pool-item membership.

The parquet holds S3
URIs and label/scalar values, not raw bytes: files stay in the content-addressed pool and
a backend reads them through s3fs or downloads them, so a snapshot is metadata-sized and cheap to build inline.
"""

import asyncio
import io
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa

from omnitrain.core import constants as C
from omnitrain.db.base import get_sessionmaker
from omnitrain.db.models import (
    Annotation,
    DatasetItem,
    DatasetVersion,
    DatasetVersionItem,
    LabelClass,
    Project,
    TabularFeatures,
    TextFeatures,
)
from omnitrain.domain.boxes import boxes_json
from omnitrain.domain.table_columns import is_number_column
from omnitrain.domain.task_registry import ColumnSpec, SnapshotContext, TaskDescriptor, get_task_descriptor
from omnitrain.domain.token_tags import tag_count_error, tags_cell
from omnitrain.services import storage
from omnitrain.services.augmentation import materialize_augmentations
from omnitrain.services.derived_items import delete_derived_items
from omnitrain.services.preprocessing import materialize_preprocessing

logger = logging.getLogger(__name__)

# The `_split_idx` column holds the split as 0/1/2 (train/validation/test). Nothing reads it back (backends use the
# `split` column); snapshots stored before it was renamed carry it under its old name, which is harmless.
SPLIT_INDEX = {"train": 0, "validation": 1, "test": 2}


@dataclass
class AnnotationView:
    class_id: uuid.UUID | None
    annotation_type: str
    label_structured: Any = None
    label_text_sequence: str | None = None


@dataclass
class SnapshotMember:
    """One version item with everything a column resolver may need."""

    item_id: uuid.UUID
    split_type: str
    storage_url: str | None = None
    raw_text: str | None = None
    features_json: dict[str, Any] | None = None
    annotations: list[AnnotationView] = field(default_factory=list)


def resolve_column_value(col: ColumnSpec, member: SnapshotMember, class_name_by_id: dict[uuid.UUID, str]) -> Any:
    match col.kind:
        case "storage_uri":
            return f"s3://{C.BUCKET_DATASETS}/{member.storage_url}" if member.storage_url else None
        case "inline_text":
            return member.raw_text
        case "split":
            return member.split_type
        case "split_index":
            return SPLIT_INDEX[member.split_type]
        case "item_id":
            return str(member.item_id)
        case "label":
            # Token tags: the item's tags in one space-separated cell, one tag per word of its text. A tag list that
            # does not fit the text (it was validated when written, so this only guards old or imported data) is no
            # label at all, so the trainer leaves the row out instead of pairing words with the wrong tags.
            tagged = next((a for a in member.annotations if a.annotation_type == "token_tags"), None)
            if tagged is not None:
                cell = tags_cell(tagged.label_structured)
                if cell is None or (member.raw_text is not None and tag_count_error(cell.split(), member.raw_text)):
                    return None
                return cell
            classification = next((a for a in member.annotations if a.class_id is not None), None)
            if classification is not None and classification.class_id is not None:
                return class_name_by_id.get(classification.class_id)
            # Regression targets are stored as {value: number} in label_structured, since
            # annotations were designed classification-first.
            structured = member.annotations[0].label_structured if member.annotations else None
            return structured.get("value") if isinstance(structured, dict) else None
        case "scalar":
            return (member.features_json or {}).get(col.name)
        case "text_sequence_label":
            seq = next((a for a in member.annotations if a.annotation_type == "text_sequence"), None)
            return seq.label_text_sequence if seq else None
        case "boxes":
            return boxes_json(
                [(a.class_id, a.label_structured) for a in member.annotations if a.annotation_type == "bounding_box"],
                class_name_by_id,
            )
    raise ValueError(f"Unknown column kind: {col.kind}")


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str) and value.strip():
        try:
            float(value)
        except ValueError:
            return False
        return True
    return False


def number_as_text(value: Any) -> str:
    """A number found in a text column, as text: a whole number without ".0" (7.0 -> "7"), any other number in its
    shortest round-trip form. Training, serving and every generated client spell it the same way."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value) if isinstance(value, float) else str(value)


def scalar_column_type(values: list[Any]) -> pa.DataType:
    """A tabular feature column is a number column when most of its non-empty cells are numbers (a stray "n/a" in a
    column of numbers then becomes a null), and a text column otherwise, its values kept as text for the backend to
    encode. Deciding it here, from the data, is what lets a user upload a table with text columns at all: casting
    every column to a number would empty a column such as "job" or "month" without a word."""
    filled = [v for v in values if v is not None and not (isinstance(v, str) and not v.strip())]
    numbers = sum(1 for v in filled if _is_number(v))
    return pa.float64() if is_number_column(len(filled), numbers) else pa.string()


def _arrow_type(col: ColumnSpec, task: TaskDescriptor) -> pa.DataType:
    if col.kind == "scalar":
        return pa.float64()
    if col.kind == "split_index":
        return pa.int32()
    # A label column normally holds a class name, but a regression target holds a number.
    if col.kind == "label" and task.output is not None and task.output.column == col.name:
        if task.output.kind == "regression":
            return pa.float64()
    return pa.string()


def _coerce(value: Any, typ: pa.DataType, scalar: bool = False) -> Any:
    if value is None:
        return None
    if pa.types.is_floating(typ):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None  # a non-numeric cell in a numeric column becomes a null, not a failed build
    if scalar and pa.types.is_string(typ):
        # A tabular text column. A number in it (an id such as 7 among "a7") or a bool is kept as its text; an empty
        # cell is missing, as it is in a number column.
        if isinstance(value, bool):
            return str(value).lower()
        if not isinstance(value, str):
            return number_as_text(value)
        return value if value.strip() else None
    return value


def derive_columns(task: TaskDescriptor, members: list[SnapshotMember]) -> list[ColumnSpec]:
    """The task columns, plus dataset-defined scalar columns for tabular tasks, plus the two synthetic ones."""
    scalar: list[ColumnSpec] = []
    if task.modality == "tabular" and not any(c.kind == "scalar" for c in task.columns):
        # Tabular feature columns are dataset-defined: take the union of keys in first-seen order.
        seen: dict[str, None] = {}
        for m in members:
            for key in m.features_json or {}:
                seen.setdefault(key, None)
        scalar = [ColumnSpec(name=k, kind="scalar") for k in seen]
    return [
        *task.columns,
        *scalar,
        ColumnSpec(name=C.SPLIT_INDEX_COLUMN_NAME, kind="split_index"),
        ColumnSpec(name=C.ITEM_ID_COLUMN_NAME, kind="item_id"),
    ]


def build_rows(
    columns: list[ColumnSpec], members: list[SnapshotMember], class_name_by_id: dict[uuid.UUID, str]
) -> list[dict[str, Any]]:
    return [{c.name: resolve_column_value(c, m, class_name_by_id) for c in columns} for m in members]


def class_counts(task: TaskDescriptor, columns: list[ColumnSpec], rows: list[dict[str, Any]]) -> dict[str, int] | None:
    """Class distribution, classification tasks only (a regression target is also kind=label but numeric)."""
    label = next((c for c in columns if c.kind == "label"), None)
    if label is None or not task.annotation.requires_label_classes:
        return None
    if task.output is not None and task.output.kind == "tokens":
        return None  # a cell holds a whole text's tags, not one class
    counts: dict[str, int] = {}
    for row in rows:
        value = row[label.name]
        if isinstance(value, str):
            counts[value] = counts.get(value, 0) + 1
    return counts


def to_parquet_bytes(task: TaskDescriptor, columns: list[ColumnSpec], rows: list[dict[str, Any]]) -> bytes:
    types = {
        c.name: scalar_column_type([r[c.name] for r in rows]) if c.kind == "scalar" else _arrow_type(c, task)
        for c in columns
    }
    arrays = [
        pa.array([_coerce(r[c.name], types[c.name], c.kind == "scalar") for r in rows], type=types[c.name])
        for c in columns
    ]
    table = pa.Table.from_arrays(arrays, schema=pa.schema([(c.name, types[c.name]) for c in columns]))
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def build_manifest(
    members: list[SnapshotMember], class_names: list[str], counts: dict[str, int] | None, columns: list[ColumnSpec]
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "itemCount": len(members),
        "classCount": len(class_names),
        "classes": class_names,
        "columns": [c.model_dump(by_alias=True) for c in columns],
        "createdAt": datetime.now(UTC).isoformat(),
    }
    if counts is not None:
        manifest["classCounts"] = counts
    return manifest


# -- Orchestration (DB + S3) -----------------------------------------------------------------


async def _load_members(session, version_id: uuid.UUID) -> list[SnapshotMember]:
    rows = (
        await session.execute(
            sa.select(DatasetVersionItem.item_id, DatasetVersionItem.split_type, DatasetItem.storage_url)
            .join(DatasetItem, DatasetItem.id == DatasetVersionItem.item_id)
            .where(DatasetVersionItem.version_id == version_id)
            .order_by(DatasetItem.id)
        )
    ).all()
    members = {r.item_id: SnapshotMember(r.item_id, r.split_type, r.storage_url) for r in rows}
    in_version = sa.select(DatasetVersionItem.item_id).where(DatasetVersionItem.version_id == version_id)

    for item_id, raw_text in (
        await session.execute(
            sa.select(TextFeatures.item_id, TextFeatures.raw_text).where(TextFeatures.item_id.in_(in_version))
        )
    ).all():
        members[item_id].raw_text = raw_text
    for item_id, features in (
        await session.execute(
            sa.select(TabularFeatures.item_id, TabularFeatures.features_json).where(
                TabularFeatures.item_id.in_(in_version)
            )
        )
    ).all():
        members[item_id].features_json = features
    for a in (
        await session.execute(
            sa.select(Annotation)
            .where(Annotation.item_id.in_(in_version))
            .order_by(Annotation.created_at, Annotation.id)
        )
    ).scalars():
        members[a.item_id].annotations.append(
            AnnotationView(a.class_id, a.annotation_type, a.label_structured, a.label_text_sequence)
        )
    return list(members.values())


async def build_snapshot(version_id: uuid.UUID) -> None:
    """Build the parquet and manifest, then flip building -> ready | failed. Never raises."""
    sessionmaker = get_sessionmaker()
    loop = asyncio.get_running_loop()
    preprocessing_config: dict[str, Any] | None = None
    preprocessing_replay: dict[str, Any] | None = None
    augmentation_config: dict[str, Any] | None = None
    preprocessed = 0
    augmented = 0
    try:
        # Phase 1 (only when requested): materialize preprocessed replacements, then augmented
        # train-split copies, as real items, so the membership load below, and with it the
        # parquet, manifest and counts, includes them unchanged. Preprocessing runs first so a
        # train-split augmented copy is made from the preprocessed item, not the raw original.
        async with sessionmaker() as session:
            version = await session.get(DatasetVersion, version_id)
            if version is None:
                raise ValueError(f"Version {version_id} not found")
            preprocessing_config = version.preprocessing_config
            augmentation_config = version.augmentation_config
        if preprocessing_config:
            result = await materialize_preprocessing(version_id)
            preprocessed = result.created
            preprocessing_replay = result.replay
            if result.skipped:
                preprocessing_config = {**preprocessing_config, "skippedItems": result.skipped}
        if augmentation_config:
            result = await materialize_augmentations(version_id)
            augmented = result.created
            if result.skipped:
                augmentation_config = {**augmentation_config, "skippedItems": result.skipped}

        async with sessionmaker() as session:
            version = await session.get(DatasetVersion, version_id)
            if version is None:
                raise ValueError(f"Version {version_id} not found")
            project = await session.get(Project, version.dataset_id)
            if project is None:
                raise ValueError(f"Version {version_id} project not found")
            task = get_task_descriptor(project.task)
            members = await _load_members(session, version_id)
            class_rows = (
                (
                    await session.execute(
                        sa.select(LabelClass).where(
                            LabelClass.dataset_id == version.dataset_id, LabelClass.is_active.is_(True)
                        )
                    )
                )
                .scalars()
                .all()
            )
            class_name_by_id = {c.class_id: c.name for c in class_rows}
            class_names = [c.name for c in class_rows]

        columns = derive_columns(task, members)
        rows = build_rows(columns, members, class_name_by_id)
        counts = class_counts(task, columns, rows)
        manifest = build_manifest(members, class_names, counts, columns)

        parquet_key = storage.snapshot_parquet_key(str(version_id))

        def _write() -> None:
            data = to_parquet_bytes(task, columns, rows)
            storage.upload_bytes(C.BUCKET_DATASETS, parquet_key, data, "application/octet-stream")
            storage.upload_bytes(
                C.BUCKET_DATASETS,
                storage.snapshot_manifest_key(str(version_id)),
                json.dumps(manifest, indent=2).encode(),
                "application/json",
            )

        await loop.run_in_executor(None, _write)

        async with sessionmaker() as session:
            await session.execute(
                sa.update(DatasetVersion)
                .where(DatasetVersion.id == version_id, DatasetVersion.status == "building")
                .values(
                    status="ready",
                    item_count=len(members),
                    class_count=len(class_names),
                    parquet_key=parquet_key,
                    preprocessed_count=preprocessed,
                    preprocessing_config=preprocessing_config,
                    preprocessing_replay=preprocessing_replay,
                    augmented_count=augmented,
                    augmentation_config=augmentation_config,
                    built_at=sa.func.now(),
                )
            )
            await session.commit()
    except Exception as e:
        logger.exception("Snapshot build failed for version %s", version_id)
        try:
            async with sessionmaker() as session:
                await session.execute(
                    sa.update(DatasetVersion)
                    .where(DatasetVersion.id == version_id, DatasetVersion.status == "building")
                    .values(status="failed", failed_message=str(e))
                )
                await session.commit()
        except Exception:
            # Startup recovery fails any version left in `building`, so this is not fatal.
            logger.exception("Could not record snapshot failure for version %s", version_id)
        if preprocessing_config or augmentation_config:
            await _discard_partial_derivations(version_id, preprocessing_config, augmentation_config)


async def _discard_partial_derivations(
    version_id: uuid.UUID, preprocessing_config: dict[str, Any] | None, augmentation_config: dict[str, Any] | None
) -> None:
    """A failed build must not leave half a preprocessing or augmentation behind: its rows and S3
    objects are useless (nothing trains on a failed snapshot) and would otherwise linger until the
    version is deleted."""
    try:
        loop = asyncio.get_running_loop()
        if preprocessing_config:
            await loop.run_in_executor(
                None, storage.delete_prefix, C.BUCKET_DATASETS, storage.preprocessed_prefix(str(version_id))
            )
        if augmentation_config:
            await loop.run_in_executor(
                None, storage.delete_prefix, C.BUCKET_DATASETS, storage.augmented_prefix(str(version_id))
            )
        async with get_sessionmaker()() as session:
            await delete_derived_items(session, version_id)
            await session.commit()
    except Exception:
        logger.exception("Could not discard partial preprocessing/augmentation for version %s", version_id)


async def read_snapshot_manifest(version_id: uuid.UUID | str) -> SnapshotContext:
    """Rebuild the SnapshotContext for a backend's compiler from a stored manifest."""
    raw = await asyncio.get_running_loop().run_in_executor(
        None, storage.download_bytes, C.BUCKET_DATASETS, storage.snapshot_manifest_key(str(version_id))
    )
    manifest = json.loads(raw)
    return SnapshotContext(
        columns=[ColumnSpec(**c) for c in manifest["columns"]],
        label_class_names=manifest["classes"],
        class_counts=manifest.get("classCounts"),
    )
