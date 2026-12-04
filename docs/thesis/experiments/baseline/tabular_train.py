"""Baseline (tabular): train, evaluate and export a classifier in code, the work one platform run does for a table.

Usage: python tabular_train.py data.csv label_column out_dir
"""

import json
import pathlib
import sys

import numpy as np
import onnx.helper
import onnxruntime as ort
import pandas as pd
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# skl2onnx passes bools in an int list for a tree ensemble that handles missing values; protobuf refuses them.
_make_attribute = onnx.helper.make_attribute


def _ints_not_bools(key, value, *args, **kwargs):
    if isinstance(value, (list, tuple, np.ndarray)) and any(isinstance(v, (bool, np.bool_)) for v in value):
        value = [int(v) for v in value]
    return _make_attribute(key, value, *args, **kwargs)


onnx.helper.make_attribute = _ints_not_bools


def main(csv_path: str, label: str, out: str) -> dict:
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path).drop_duplicates()
    x = df.drop(columns=[label]).astype("float32")
    y = df[label].astype(str)
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.3, stratify=y, random_state=0)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=0)
    model = Pipeline(
        [
            ("impute", SimpleImputer()),
            ("scale", StandardScaler()),
            ("classify", HistGradientBoostingClassifier(random_state=0)),
        ]
    )
    model.fit(x_train, y_train)
    print("validation accuracy:", accuracy_score(y_val, model.predict(x_val)))
    print(classification_report(y_test, model.predict(x_test)))
    onx = to_onnx(
        model,
        initial_types=[("input", FloatTensorType([None, x.shape[1]]))],
        options={HistGradientBoostingClassifier: {"zipmap": False}},
    )
    (out_dir / "model.onnx").write_bytes(onx.SerializeToString())
    manifest = {"columns": list(x.columns), "classes": [str(c) for c in model.classes_]}
    (out_dir / "model.json").write_text(json.dumps(manifest, indent=2))
    session = ort.InferenceSession(str(out_dir / "model.onnx"))
    probabilities = session.run(None, {"input": x_test.to_numpy()})[1]
    onnx_names = [manifest["classes"][i] for i in np.argmax(probabilities, axis=1)]
    return {
        "testAccuracy": accuracy_score(y_test, model.predict(x_test)),
        "onnxAgreesWithModel": float(np.mean(np.array(onnx_names) == model.predict(x_test))),
    }


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:4])))
