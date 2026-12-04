"""Prepares the three public datasets of the case studies (Chương 4, @sec:test-cases) as a user would hand them to
the platform: CSV files and a folder of images, one per official split.

    python -I prepare.py <raw dir> <out dir>

<raw dir> holds what was downloaded, unchanged:
  bank+marketing.zip                    UCI Bank Marketing (id 222), CC BY 4.0
  beans-{train,validation,test}.parquet Hugging Face AI-Lab-Makerere/beans, MIT
  vsfc-{train,validation,test}.parquet  Hugging Face uitnlp/vietnamese_students_feedback (UIT-VSFC)

Bank Marketing has no official split, so it is split here once, stratified on the label, 70/15/15, seed 42; the
other two keep the split their authors published. Bank's `duration` column is dropped, as the dataset's own
description says to do for a realistic model (the call length is only known after the call). Nothing else is
cleaned: missing values stay as the dataset writes them ("unknown").
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BEANS = ["angular_leaf_spot", "bean_rust", "healthy"]
VSFC = ["negative", "neutral", "positive"]
SPLITS = ["train", "validation", "test"]


def bank(raw: Path, out: Path) -> dict:
    outer = zipfile.ZipFile(raw / "bank+marketing.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
    df = pd.read_csv(io.BytesIO(inner.read("bank-full.csv")), sep=";")
    df = df.drop(columns=["duration"])
    rng = np.random.default_rng(42)
    parts = {s: [] for s in SPLITS}
    for _, group in df.groupby("y"):
        idx = rng.permutation(group.index.to_numpy())
        a, b = int(len(idx) * 0.70), int(len(idx) * 0.85)
        parts["train"].append(idx[:a])
        parts["validation"].append(idx[a:b])
        parts["test"].append(idx[b:])
    (out / "bank").mkdir(parents=True, exist_ok=True)
    counts = {}
    for s in SPLITS:
        rows = df.loc[np.sort(np.concatenate(parts[s]))]
        rows.to_csv(out / "bank" / f"{s}.csv", index=False)
        counts[s] = {"rows": len(rows), **rows["y"].value_counts().to_dict()}
    return {"columns": list(df.columns), "splits": counts}


def beans(raw: Path, out: Path) -> dict:
    counts = {}
    for s in SPLITS:
        df = pd.read_parquet(raw / f"beans-{s}.parquet")
        counts[s] = {}
        for i, row in df.iterrows():
            name = BEANS[int(row["labels"])]
            folder = out / "beans" / s / name
            folder.mkdir(parents=True, exist_ok=True)
            stem = Path(row["image_file_path"]).name or f"{s}_{i}.jpg"
            (folder / stem).write_bytes(row["image"]["bytes"])
            counts[s][name] = counts[s].get(name, 0) + 1
    return {"splits": counts}


def vsfc(raw: Path, out: Path) -> dict:
    (out / "vsfc").mkdir(parents=True, exist_ok=True)
    counts = {}
    for s in SPLITS:
        df = pd.read_parquet(raw / f"vsfc-{s}.parquet")
        df = pd.DataFrame({"sentence": df["sentence"].str.strip(), "sentiment": df["sentiment"].map(lambda v: VSFC[int(v)])})
        df.to_csv(out / "vsfc" / f"{s}.csv", index=False)
        counts[s] = {"rows": len(df), **df["sentiment"].value_counts().to_dict()}
    return {"splits": counts}


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    summary = {"bank": bank(raw, out), "beans": beans(raw, out), "vsfc": vsfc(raw, out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=int))
