"""The evaluation report for a clustering model.

There are no labels, so the report describes the clusters themselves: how tight and how far apart they are
(silhouette, Davies-Bouldin, Calinski-Harabasz, inertia) and how big each one is. The distances are measured in the
space the model clusters in (after its imputation and scaling), which the caller provides as `embed`. The metrics are
computed here with numpy, to the same definitions as scikit-learn's.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from omnitrain.domain.evaluate import pick_eval_split
from omnitrain.plugins.backends.base import EvalResult, LoadedModel

# The silhouette compares every pair of rows, so it is measured on a fixed random sample of at most this many.
SILHOUETTE_SAMPLE = 2000
_SEED = 0


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(squared, 0))


def silhouette(x: np.ndarray, assigned: np.ndarray) -> float | None:
    """The mean silhouette (-1..1, higher is better) over a sample, or None when there are not at least two clusters
    and more rows than clusters."""
    if len(x) > SILHOUETTE_SAMPLE:
        chosen = np.random.default_rng(_SEED).choice(len(x), SILHOUETTE_SAMPLE, replace=False)
        x, assigned = x[chosen], assigned[chosen]
    clusters, index = np.unique(assigned, return_inverse=True)
    k, n = len(clusters), len(x)
    if k < 2 or n <= k:
        return None
    onehot = np.eye(k)[index]
    counts = onehot.sum(axis=0)
    sums = _distances(x, x) @ onehot  # each row's total distance to each cluster
    own = sums[np.arange(n), index]
    own_count = counts[index]
    a = np.where(own_count > 1, own / np.maximum(own_count - 1, 1), 0)
    others = sums / counts
    others[np.arange(n), index] = np.inf
    b = others.min(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(own_count > 1, (b - a) / np.maximum(a, b), 0)
    return float(np.nan_to_num(s).mean())


def _centroids(x: np.ndarray, assigned: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clusters, index = np.unique(assigned, return_inverse=True)
    centres = np.stack([x[index == i].mean(axis=0) for i in range(len(clusters))])
    return centres, index, np.bincount(index, minlength=len(clusters))


def davies_bouldin(x: np.ndarray, assigned: np.ndarray) -> float | None:
    """Lower is better: how large each cluster is compared with its distance to the nearest one."""
    centres, index, _ = _centroids(x, assigned)
    k = len(centres)
    if k < 2 or len(x) <= k:
        return None
    spread = np.array([np.linalg.norm(x[index == i] - centres[i], axis=1).mean() for i in range(k)])
    between = _distances(centres, centres)
    if np.allclose(spread, 0) or np.allclose(between, 0):
        return 0.0
    between[between == 0] = np.inf
    ratios = (spread[:, None] + spread[None, :]) / between
    np.fill_diagonal(ratios, 0)
    return float(ratios.max(axis=1).mean())


def calinski_harabasz(x: np.ndarray, assigned: np.ndarray) -> float | None:
    """Higher is better: between-cluster spread over within-cluster spread."""
    centres, index, counts = _centroids(x, assigned)
    k, n = len(centres), len(x)
    if k < 2 or n <= k:
        return None
    within = float(((x - centres[index]) ** 2).sum())
    between = float((counts[:, None] * (centres - x.mean(axis=0)) ** 2).sum())
    return 1.0 if within == 0 else between * (n - k) / (within * (k - 1))


def inertia_per_row(x: np.ndarray, assigned: np.ndarray) -> float:
    """The mean squared distance from a row to the centre of its cluster."""
    centres, index, _ = _centroids(x, assigned)
    return float(((x - centres[index]) ** 2).sum(axis=1).mean())


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def evaluate_clustering(
    model: LoadedModel,
    df: pd.DataFrame,
    split_column: str,
    item_id_column: str,
    *,
    cluster_names: list[str],
    embed: Callable[[pd.DataFrame], Any],
    batch_size: int,
) -> EvalResult | None:
    rows, split_used = pick_eval_split(df, split_column)
    rows = rows.reset_index(drop=True)
    if len(rows) == 0:
        return None
    inputs = list(model.input_columns)
    name = model.output.name
    batches = [model.predict(rows.iloc[i : i + batch_size][inputs]) for i in range(0, len(rows), batch_size)]
    predictions = pd.concat(batches, ignore_index=True)
    assigned = predictions[f"{name}_predictions"].to_numpy()
    x = np.asarray(embed(rows[inputs]), dtype=np.float64)

    sizes = {cluster: int((assigned == cluster).sum()) for cluster in cluster_names}
    report: dict[str, Any] = {
        "schemaVersion": 1,
        "kind": "clustering",
        "split": split_used,
        "outputFeature": name,
        "outputType": "cluster",
        "rowCount": len(rows),
        "overall": {
            "silhouette": _rounded(silhouette(x, assigned)),
            "daviesBouldin": _rounded(davies_bouldin(x, assigned)),
            "calinskiHarabasz": _rounded(calinski_harabasz(x, assigned)),
            "inertiaPerRow": _rounded(inertia_per_row(x, assigned)),
        },
        "clusters": [
            {"label": cluster, "size": size, "share": round(size / len(rows), 4)} for cluster, size in sizes.items()
        ],
        "topErrors": [],
    }
    download = predictions.copy()
    if item_id_column in rows.columns:
        download[item_id_column] = rows[item_id_column].values
    return EvalResult(report=report, predictions=download)
