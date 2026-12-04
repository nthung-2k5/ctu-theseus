"""Runs inside an unpacked Python devkit bundle, with the bundle's own requirements only (onnxruntime, numpy, Pillow):
predicts every test item of a case study with the generated client and writes [{label, prediction}] as JSON.

    python client_predict.py <bank|beans|vsfc> <data dir> <out.json>

The bundle directory must be the current directory, so `omnitrain_client` is the bundle's own file.
"""

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
from omnitrain_client import OmniTrainClient  # noqa: E402


def number_or_text(value: str):
    """What the web importer does with a CSV cell: a number when it reads as one, else the text."""
    try:
        return float(value) if value.strip() != "" else value
    except ValueError:
        return value


def top(prediction: dict) -> str:
    return max(prediction, key=prediction.get)


def main(case: str, data: str, out: str) -> None:
    client = OmniTrainClient()
    rows = []
    started = time.perf_counter()
    if case == "beans":
        folder = os.path.join(data, "beans", "test")
        for label in sorted(os.listdir(folder)):
            for name in sorted(os.listdir(os.path.join(folder, label))):
                rows.append({"file": name, "label": label, "prediction": top(client.predict(os.path.join(folder, label, name)))})
    else:
        label_column, path = ("y", "bank/test.csv") if case == "bank" else ("sentiment", "vsfc/test.csv")
        with open(os.path.join(data, path), encoding="utf-8", newline="") as f:
            for record in csv.DictReader(f):
                label = record.pop(label_column)
                value = {k: number_or_text(v) for k, v in record.items()} if case == "bank" else record["sentence"]
                rows.append({"label": label, "prediction": top(client.predict(value))})
    seconds = time.perf_counter() - started
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "seconds": seconds}, f)
    print(f"{case}: {len(rows)} items in {seconds:.1f} s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
