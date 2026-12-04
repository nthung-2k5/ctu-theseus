"""Snapshot parquet -> the feature matrix and labels scikit-learn fits on (pandas only, no scikit-learn import).

`features` is the one place a frame becomes model input, used by training and by serving alike, so a trained model
is always fed what it was fitted on.
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

# What a missing cell of a text column becomes: one more category, the same in training, serving and the ONNX graph
# (which is handed this string by the client, since a string tensor has no NaN).
MISSING_TEXT = ""


def features(frame: pd.DataFrame, input_kind: str, columns: list[str], text_columns: list[str] | None = None) -> Any:
    """Text: one string per row (a missing text is the empty string). Records: a frame of the input columns, a number
    column numeric (a missing or non-numeric cell becoming NaN, which the models either handle or have imputed) and a
    text column (`text_columns`) as strings, a missing cell becoming `MISSING_TEXT`."""
    if input_kind == "text":
        return frame[columns[0]].fillna("").astype(str)
    text = set(text_columns or ())
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        if column in text:
            out[column] = frame[column].map(lambda v: MISSING_TEXT if _missing(v) else _as_text(v)).astype(object)
        else:
            out[column] = pd.to_numeric(frame[column], errors="coerce")
    return out


def _missing(value: Any) -> bool:
    return (
        value is None or (isinstance(value, float) and value != value) or (isinstance(value, str) and not value.strip())
    )


def _as_text(value: Any) -> str:
    """A cell as the snapshot stores a text column's value (services/snapshot._coerce), so a number sent at serving
    time (7, 7.0) finds the category it was trained as ("7")."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value) if isinstance(value, float) else str(value)


def text_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """The input columns the snapshot stored as text (see services/snapshot.scalar_column_type)."""
    return [c for c in columns if c in frame.columns and not pd.api.types.is_numeric_dtype(frame[c].dtype)]


def labels(frame: pd.DataFrame, kind: str, column: str) -> pd.Series:
    """Class names as strings (classification) or floats (regression); a missing or unparseable label is NaN/None."""
    if kind == "regress":
        return pd.to_numeric(frame[column], errors="coerce")
    return frame[column].map(lambda v: None if pd.isna(v) else str(v))


@dataclass
class Split:
    x: Any
    y: pd.Series

    def __len__(self) -> int:
        return len(self.y)


def prepare(df: pd.DataFrame, config: dict[str, Any], split_column: str) -> dict[str, Split]:
    """Each snapshot split ("train", "validation", "test") as features and labels: the labelled rows of a supervised
    task, every row of clustering (whose labels are all None) and of anomaly detection (whose labels, where there are
    any, are only for scoring)."""
    df = df.reset_index(drop=True)
    columns: list[str] = config["inputColumns"]
    input_kind = "text" if "text" in config else "record"
    categorical: list[str] = config.get("textColumns") or []
    kind: str = config["task"]
    label_column: str | None = config["labelColumn"]

    if kind in ("cluster", "anomaly"):
        y_all = (
            labels(df, "classify", label_column)
            if label_column and label_column in df.columns
            else pd.Series([None] * len(df), index=df.index, dtype=object)
        )
        usable = pd.Series(True, index=df.index)
    else:
        y_all = labels(df, kind, label_column)
        usable = y_all.notna()
    if input_kind == "text":
        usable &= df[columns[0]].notna() & df[columns[0]].astype(str).str.strip().ne("")

    out: dict[str, Split] = {}
    for name in ("train", "validation", "test"):
        rows = df[usable & (df[split_column] == name)]
        out[name] = Split(x=features(rows, input_kind, columns, categorical), y=y_all[rows.index])
    return out
