"""The evaluation report for an anomaly detector.

The model learned from unlabelled rows, so the report always says how much it flags and how its scores spread. When
the evaluated split has rows the user labelled, it also says how well the scores separate the anomalies: ROC AUC and
average precision rank every labelled row by score, precision, recall and F1 judge the model's own flags. The label
that means "anomaly" is the project's `anomaly` class; every other label counts as normal. Computed with numpy, to the
same definitions as scikit-learn's.
"""

from typing import Any

import numpy as np
import pandas as pd

from omnitrain.domain.evaluate import pick_eval_split
from omnitrain.plugins.backends.base import EvalResult, LoadedModel


def roc_auc(positive: np.ndarray, score: np.ndarray) -> float | None:
    """The chance a random anomaly scores above a random normal row (ties count half). None without both kinds."""
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(positive: np.ndarray, score: np.ndarray) -> float | None:
    """Precision averaged over the recall gained at each distinct score threshold. None without anomalies."""
    if not positive.any():
        return None
    order = np.argsort(-score, kind="stable")
    sorted_score, hits = score[order], positive[order].astype(float)
    # The last position of each run of equal scores: a threshold cannot split a tie.
    ends = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])
    true_positive = np.cumsum(hits)[ends]
    precision = true_positive / (ends + 1)
    recall = true_positive / hits.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def evaluate_anomaly(
    model: LoadedModel,
    df: pd.DataFrame,
    split_column: str,
    item_id_column: str,
    *,
    label_column: str,
    positive_class: str | None,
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
    score = predictions[f"{name}_score"].to_numpy(dtype=np.float64)
    flagged = (predictions[f"{name}_predictions"] == "anomaly").to_numpy()

    labels = rows[label_column] if label_column in rows.columns else pd.Series([None] * len(rows))
    labelled = labels.notna().to_numpy() & (positive_class is not None)
    positive = (labels == positive_class).to_numpy() & labelled

    overall: dict[str, Any] = {
        "flaggedShare": round(float(flagged.mean()), 4),
        "meanScore": round(float(score.mean()), 4),
    }
    if labelled.any():
        truth, found = positive[labelled], flagged[labelled]
        true_positive = float((truth & found).sum())
        precision = _ratio(true_positive, found.sum())
        recall = _ratio(true_positive, truth.sum())
        overall["rocAuc"] = _rounded(roc_auc(truth, score[labelled]))
        overall["averagePrecision"] = _rounded(average_precision(truth, score[labelled]))
        if truth.any():
            overall["precision"] = round(precision, 4)
            overall["recall"] = round(recall, 4)
            overall["f1"] = round(_ratio(2 * precision * recall, precision + recall), 4)

    report: dict[str, Any] = {
        "schemaVersion": 1,
        "kind": "anomaly",
        "split": split_used,
        "outputFeature": name,
        "outputType": "anomaly",
        "rowCount": len(rows),
        "overall": overall,
        "labelled": {"rows": int(labelled.sum()), "anomalies": int(positive.sum())},
        "scores": {
            "min": round(float(score.min()), 4),
            "median": round(float(np.median(score)), 4),
            "p95": round(float(np.percentile(score, 95)), 4),
            "max": round(float(score.max()), 4),
        },
        "topErrors": [],
    }
    download = predictions.copy()
    if item_id_column in rows.columns:
        download[item_id_column] = rows[item_id_column].values
    download[f"{name}_actual"] = labels.values
    return EvalResult(report=report, predictions=download)
