"""Tabular preprocessing. Samples are the item's features_json dict; only numeric columns are touched.

Statistics are fit once, from the snapshot's TRAIN split only (see services/preprocessing.py), so
nothing about validation or test leaks into how a value is scaled.
"""

from collections.abc import Sequence
from typing import Any

from omnitrain.domain.tabular_stats import ColumnBounds, ColumnStats, column_bounds, column_stats, is_number
from omnitrain.plugins.preprocessing.base import NoParams, Preprocessing


def _pairs_to_json(state: Any) -> dict[str, list[float]]:
    return {column: [a, b] for column, (a, b) in (state or {}).items()}


def _pairs_from_json(data: Any) -> dict[str, tuple[float, float]]:
    return {column: (float(a), float(b)) for column, (a, b) in (data or {}).items()}


class Standardize(Preprocessing):
    """Per-column statistics fit on the train split, applied by the subclass to numeric cells."""

    state_to_json = staticmethod(_pairs_to_json)
    state_from_json = staticmethod(_pairs_from_json)
    modality = "tabular"
    id = "tabular_standardize"
    label = "Standardize (z-score)"
    description = "Scale every numeric column to zero mean and unit variance, fit on the train split."
    order = 10

    @classmethod
    def fit(cls, samples: Sequence[Any]) -> ColumnStats:
        return column_stats(list(samples))

    @classmethod
    def apply(cls, sample: dict[str, Any], params: NoParams, state: Any = None) -> dict[str, Any]:
        stats: ColumnStats = state or {}
        out = dict(sample)
        for key, value in sample.items():
            if is_number(value) and key in stats:
                mean, std = stats[key]
                if std > 0:
                    out[key] = (value - mean) / std
        return out


class MinMax(Preprocessing):
    state_to_json = staticmethod(_pairs_to_json)
    state_from_json = staticmethod(_pairs_from_json)
    modality = "tabular"
    id = "tabular_min_max"
    label = "Min-max scale"
    description = "Scale every numeric column to the 0-1 range, fit on the train split."
    order = 20

    @classmethod
    def fit(cls, samples: Sequence[Any]) -> ColumnBounds:
        return column_bounds(list(samples))

    @classmethod
    def apply(cls, sample: dict[str, Any], params: NoParams, state: Any = None) -> dict[str, Any]:
        bounds: ColumnBounds = state or {}
        out = dict(sample)
        for key, value in sample.items():
            if is_number(value) and key in bounds:
                lo, hi = bounds[key]
                if hi > lo:
                    out[key] = (value - lo) / (hi - lo)
        return out
