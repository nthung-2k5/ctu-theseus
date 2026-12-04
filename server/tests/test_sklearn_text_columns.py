"""A table with text columns ("job", "month", ...), end to end: the snapshot keeps them as text, the scikit-learn
backend one-hot encodes them inside the model, and serving, the ONNX export and the generated Python client all feed
them the same way."""

import io
import json
import uuid

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from omnitrain.core import constants as C
from omnitrain.domain.task_registry import ColumnSpec, SnapshotContext, get_task_descriptor
from omnitrain.plugins.backends.scikit import SklearnBackend
from omnitrain.plugins.backends.scikit import train as train_mod
from omnitrain.plugins.backends.scikit.compile import SklearnHyperparameters, compile_sklearn_config
from omnitrain.services import snapshot as snap
from tests.test_sklearn_backend import Run, export, generated_client, softmax

TABULAR = get_task_descriptor("tabular_classification")
REGRESSION = get_task_descriptor("tabular_regression")
COLUMNS = ["age", "job", "contact", "balance"]


def member(features: dict):
    return snap.SnapshotMember(item_id=uuid.uuid4(), split_type="train", features_json=features)


def mixed_frame(rows: int = 240, seed: int = 0) -> pd.DataFrame:
    """The class is decided by a text column (job) and a number (balance); `contact` is noise with missing cells."""
    rng = np.random.default_rng(seed)
    jobs = ["admin.", "technician", "student", "retired"]
    out = []
    for i in range(rows):
        job = jobs[i % 4]
        balance = float(rng.normal(1000, 300))
        label = "yes" if job in ("student", "retired") or balance > 1400 else "no"
        out.append({
            "age": float(rng.integers(20, 70)), "job": job,
            "contact": None if i % 7 == 0 else ["cellular", "telephone"][i % 2], "balance": balance,
            "class": label, "split": "validation" if i % 5 == 0 else "test" if i % 6 == 0 else "train",
            C.ITEM_ID_COLUMN_NAME: f"item-{i}",
        })  # fmt: skip
    return pd.DataFrame(out)


def ctx(task=TABULAR, label="class", classes=("no", "yes")) -> SnapshotContext:
    return SnapshotContext(
        columns=[ColumnSpec(name=c, kind="scalar") for c in COLUMNS]
        + [ColumnSpec(name=label, kind="label"), ColumnSpec(name="split", kind="split")],
        label_class_names=list(classes),
    )


def train(run_factory, frame, task=TABULAR, label="class", classes=("no", "yes"), **sel):
    config = compile_sklearn_config(task, ctx(task, label, classes), SklearnHyperparameters(seed=0, **sel))
    run = run_factory(frame, config)
    return train_mod.train(run.ctx), run


@pytest.fixture
def run_factory(tmp_path, monkeypatch):
    count = iter(range(1000))
    return lambda frame, config: Run(tmp_path / f"run{next(count)}", monkeypatch, frame, config)


class TestSnapshotColumnTypes:
    def test_a_column_of_words_stays_text_and_a_column_of_numbers_stays_numeric(self):
        members = [
            member({"age": 41, "job": "admin.", "id": 7}),
            member({"age": "39", "job": "student", "id": "a7"}),
            member({"age": 50, "job": "", "id": "b8"}),
        ]
        columns = snap.derive_columns(TABULAR, members)
        rows = snap.build_rows(columns, members, {})
        table = pq.read_table(io.BytesIO(snap.to_parquet_bytes(TABULAR, columns, rows)))
        types = {f.name: str(f.type) for f in table.schema}
        assert (types["age"], types["job"], types["id"]) == ("double", "string", "string")
        assert table.column("age").to_pylist() == [41.0, 39.0, 50.0]
        # an empty cell is missing; a number in a text column is kept as its text
        assert table.column("job").to_pylist() == ["admin.", "student", None]
        assert table.column("id").to_pylist() == ["7", "a7", "b8"]

    def test_a_stray_word_in_a_column_of_numbers_is_a_missing_number(self):
        members = [member({"age": 40}), member({"age": "n/a"}), member({"age": 41})]
        columns = snap.derive_columns(TABULAR, members)
        table = pq.read_table(
            io.BytesIO(snap.to_parquet_bytes(TABULAR, columns, snap.build_rows(columns, members, {})))
        )
        assert table.column("age").to_pylist() == [40.0, None, 41.0]

    def test_label_and_split_columns_are_untouched(self):
        assert snap._coerce("", snap.pa.string()) == ""
        assert snap._coerce(" ", snap.pa.string(), scalar=False) == " "


class TestTraining:
    @pytest.mark.parametrize("model_id", ["hist_gradient_boosting", "random_forest", "logistic_regression"])
    def test_every_model_learns_from_a_text_column(self, run_factory, model_id):
        frame = mixed_frame()
        model, run = train(run_factory, frame, model_id=model_id)
        test = frame[frame["split"] == "test"]
        predicted = model.predict(test[COLUMNS])["class_predictions"].to_numpy()
        assert (predicted == test["class"].to_numpy()).mean() > 0.85
        meta = json.loads(run.uploaded["names.json"])
        assert meta["textColumns"] == ["job", "contact"]

    def test_without_the_text_column_the_task_cannot_be_learnt(self, run_factory):
        """The control: the same data with `job` emptied, as the old snapshot left it, loses the signal."""
        frame = mixed_frame()
        empty = frame.assign(job=None)
        model, _ = train(run_factory, empty)
        test = empty[empty["split"] == "test"]
        accuracy = (model.predict(test[COLUMNS])["class_predictions"].to_numpy() == test["class"].to_numpy()).mean()
        full, _ = train(run_factory, frame)
        test_full = frame[frame["split"] == "test"]
        full_accuracy = (
            full.predict(test_full[COLUMNS])["class_predictions"].to_numpy() == test_full["class"].to_numpy()
        ).mean()
        assert full_accuracy - accuracy > 0.15

    def test_serving_takes_a_category_it_never_saw_and_numbers_sent_as_text(self, run_factory):
        model, _ = train(run_factory, mixed_frame())
        row = pd.DataFrame([{"age": "45", "job": "astronaut", "contact": None, "balance": 900}])
        out = model.to_output(model.predict(row))
        assert out["kind"] == "classification" and len(out["classes"]) == 2

    def test_a_regressor_and_the_unsupervised_tasks_take_text_columns_too(self, run_factory):
        frame = mixed_frame().assign(
            target=lambda f: (
                f["balance"] / 100 + f["job"].map({"admin.": 0, "technician": 1, "student": 2, "retired": 3})
            )
        )
        model, _ = train(
            run_factory,
            frame.drop(columns="class"),
            REGRESSION,
            label="target",
            classes=(),
            model_id="hist_gradient_boosting",
        )
        test = frame[frame["split"] == "test"]
        error = np.abs(model.predict(test[COLUMNS])["target_predictions"].to_numpy() - test["target"].to_numpy()).mean()
        assert error < 1.5


class TestExport:
    @pytest.mark.parametrize("model_id", ["hist_gradient_boosting", "random_forest", "logistic_regression"])
    def test_the_graph_takes_one_vector_per_column_and_matches_the_model(self, run_factory, tmp_path, model_id):
        import onnxruntime as ort

        frame = mixed_frame()
        model, _ = train(run_factory, frame, model_id=model_id)
        path, manifest_path = export(model, tmp_path)
        session = ort.InferenceSession(str(path))
        inputs = {i.name: i for i in session.get_inputs()}
        assert list(inputs) == COLUMNS
        assert inputs["job"].type == "tensor(string)" and inputs["age"].type == "tensor(float)"
        assert [len(i.shape) for i in inputs.values()] == [1, 1, 1, 1]
        feed = {
            c: frame[c].fillna("").astype(str).to_numpy(dtype=object)
            if c in ("job", "contact")
            else frame[c].to_numpy(dtype=np.float32)
            for c in COLUMNS
        }
        logits = session.run(None, feed)[0]
        expected = np.asarray(model.predict(frame[COLUMNS])["class_probabilities"].tolist())
        assert np.abs(softmax(logits) - expected).max() < 1e-4
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert [(i["column"], i["type"]) for i in manifest["inputs"]] == [
            ("age", "number"), ("job", "string"), ("contact", "string"), ("balance", "number"),
        ]  # fmt: skip

    def test_the_generated_python_client_takes_text_values(self, run_factory, tmp_path):
        frame = mixed_frame()
        model, _ = train(run_factory, frame)
        client = generated_client(*export(model, tmp_path))
        for i in (0, 7, 13):  # row 7 has a missing contact
            row = frame.iloc[i]
            record = {c: (None if pd.isna(row[c]) else row[c]) for c in COLUMNS}
            got = client.predict(record, top_k=2)
            expected = model.golden_prediction(model.predict(frame.iloc[[i]][COLUMNS]))
            assert list(got) == list(expected)
            assert all(abs(got[k] - expected[k]) < 1e-3 for k in expected)

    def test_a_number_only_table_is_exported_as_before(self, run_factory, tmp_path):
        frame = mixed_frame().drop(columns=["job", "contact"]).assign(job=0.0, contact=1.0)
        model, _ = train(run_factory, frame)
        assert model.meta["textColumns"] == []
        path, manifest_path = export(model, tmp_path)
        assert all(i["type"] == "number" for i in json.loads(manifest_path.read_text())["inputs"])
        assert SklearnBackend.artifacts["onnx"].id == "onnx" and path.exists()
