"""Lookup over the dataset export format plugins in omnitrain/plugins/dataset_export/formats/."""

from omnitrain.domain.task_registry import TaskDescriptor
from omnitrain.plugins.dataset_export.base import DatasetExportFormat, _registry
from omnitrain.services import plugin_settings


def get_dataset_export_format(format_id: str) -> type[DatasetExportFormat]:
    """The format class for an id. Raises KeyError if it is not installed."""
    return _registry.get(format_id)


def find_dataset_export_format(format_id: str) -> type[DatasetExportFormat] | None:
    return _registry.find(format_id)


def list_dataset_export_formats(
    task: TaskDescriptor | None = None, *, include_disabled: bool = False
) -> list[type[DatasetExportFormat]]:
    """Installed formats, ordered for display; with `task`, only those that support it.

    Formats an admin switched off (for this task, when given) are left out unless `include_disabled`. Looking a format
    up by id is not filtered: an export that was already queued still runs.
    """
    formats = [
        f
        for f in _registry.all()
        if (task is None or f.supports(task))
        and (include_disabled or plugin_settings.is_enabled("dataset_export_format", f.id, task.id if task else None))
    ]
    return sorted(formats, key=lambda f: (f.order, f.id))
