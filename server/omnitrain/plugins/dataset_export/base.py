"""The dataset export format plugin base class.

To add a format: create a module in `formats/` with a subclass that sets `id` and `label`, and implement `build`.
Restart the backend; GET /api/dataset-export-formats returns it and the snapshot page offers it, with no migration or
frontend change (`dataset_exports.format` is free text).

A format is pure layout: it gets the snapshot's rows and a way to read their files, and yields zip members. The
database and S3 work is the job's (jobs/dataset_export.py).
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from omnitrain.core.plugins import Registry
from omnitrain.core.zipstream import ZipMember
from omnitrain.domain.task_registry import ColumnSpec, TaskDescriptor

_registry: Registry["DatasetExportFormat"] = Registry(
    "dataset export format", "omnitrain.plugins.dataset_export.formats"
)

# The order splits are laid out in.
SPLITS = ("train", "validation", "test")


def _plain(value: Any) -> Any:
    """A cell as plain Python: a missing value (NaN, however pandas holds it) is None."""
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and math.isnan(value) else value


@dataclass
class DatasetExportContext:
    task: TaskDescriptor
    # The snapshot's rows to export (augmented copies already left out unless asked for).
    frame: pd.DataFrame
    # The snapshot's columns, from its manifest: what `frame` holds, tabular feature columns included.
    columns: list[ColumnSpec]
    # The snapshot's class names, in its order.
    classes: list[str]
    project_name: str
    version_tag: str
    # `s3://` URIs from the frame -> local copies, in the same order, fetched a few ahead. A path is only valid until
    # the next one is asked for, so a format reads what it needs from a file and yields its member before moving on.
    files: Callable[[Sequence[str]], Iterator[Path]]

    def column(self, kind: str) -> str | None:
        """The name of the first column of `kind`, if any."""
        return next((c.name for c in self.columns if c.kind == kind), None)

    def columns_of(self, kind: str) -> list[str]:
        return [c.name for c in self.columns if c.kind == kind]

    def records(self, split: str | None = None) -> list[dict[str, Any]]:
        """The rows (of one split, when given) as plain dictionaries, in the snapshot's order."""
        rows = self.frame
        if split is not None:
            rows = rows[rows[self.column("split") or "split"] == split]
        return [{k: _plain(v) for k, v in row.items()} for row in rows.to_dict("records")]

    def splits(self) -> list[str]:
        """The splits that have rows, in order."""
        present = set(self.frame[self.column("split") or "split"].dropna())
        return [s for s in SPLITS if s in present]


class DatasetExportFormat(ABC):
    id: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str] = ""
    # Sort key in the format list.
    order: ClassVar[int] = 100

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _registry.register(cls)

    @classmethod
    def supports(cls, task: TaskDescriptor) -> bool:
        """Whether this format can lay out a snapshot of `task`."""
        return bool(task.columns)

    @classmethod
    @abstractmethod
    def build(cls, ctx: DatasetExportContext) -> Iterable[ZipMember]:
        """The export's files, in order. Consumed lazily while the zip is written, so a generator can fetch each file
        just before yielding it, and yield a summary file after the files it describes."""
