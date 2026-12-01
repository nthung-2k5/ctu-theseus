"""Clustering and anomaly detection with scikit-learn: compile, real training, serving, the reports (checked against
scikit-learn's own metrics) and the headline score."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omnitrain.core import constants as C
from omnitrain.domain.anomaly_report import average_precision, roc_auc
from omnitrain.domain.clustering_report import calinski_harabasz, davies_bouldin, silhouette
from omnitrain.domain.task_registry import ColumnSpec, SnapshotContext, get_task_descriptor
from omnitrain.plugins.backends.base import ConfigError, TrainContext
from omnitrain.plugins.backends.registry import trainable_backends
from omnitrain.plugins.backends.scikit import SklearnBackend
from omnitrain.plugins.backends.scikit import train as train_mod
from omnitrain.plugins.backends.scikit.compile import (
    SklearnHyperparameters,
    compile_sklearn_config,
    hyperparameter_specs,
)
from omnitrain.services.evaluation_score import score_from_overall

CLUSTERING = get_task_descriptor("tabular_clustering")
ANOMALY = get_task_descriptor("tabular_anomaly_detection")


def columns(*pairs):
    return [ColumnSpec(name=n, kind=k) for n, k in pairs]


CLUSTER_TABLE = SnapshotContext(columns=columns(("split", "split"), ("x1", "scalar"), ("x2", "scalar")))
ANOMALY_TABLE = SnapshotContext(
    columns=columns(("anomaly", "label"), ("split", "split"), ("x1", "scalar"), ("x2", "scalar")),
    label_class_names=["normal", "anomaly"],
)


def compile_(task, ctx, **choice):
    return compile_sklearn_config(task, ctx, SklearnHyperparameters(**choice))


def split_of(i: int) -> str:
    return "validation" if i % 5 == 0 else "test" if i % 4 == 0 else "train"


def blobs(seed: int = 0) -> pd.DataFrame:
    """Three well-separated groups of 60 rows each, in two numbers."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(180):
        centre = (0.0, 10.0, 20.0)[i % 3]
        rows.append(
            {"x1": centre + rng.normal(0, 0.6), "x2": (i % 3) * 5 + rng.normal(0, 0.6), "split": split_of(i),
             C.ITEM_ID_COLUMN_NAME: f"item-{i}", "group": i % 3}
        )  # fmt: skip
    return pd.DataFrame(rows)


def outliers(seed: int = 0, labelled: bool = True) -> pd.DataFrame:
    """200 ordinary rows around the origin and 12 far-off ones, the far ones in the test split. Only test rows are
    labelled, as a user labelling a few rows to score the model would."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(200):
        split = split_of(i)
        rows.append(
            {"x1": rng.normal(0, 1), "x2": rng.normal(0, 1), "split": split,
             "anomaly": "normal" if labelled and split == "test" else None}
        )  # fmt: skip
    for _ in range(12):
        rows.append(
            {"x1": 9 + rng.normal(0, 0.5), "x2": -9 + rng.normal(0, 0.5), "split": "test",
             "anomaly": "anomaly" if labelled else None}
        )  # fmt: skip
    frame = pd.DataFrame(rows)
    frame[C.ITEM_ID_COLUMN_NAME] = [f"item-{i}" for i in range(len(frame))]
    return frame


class Run:
    def __init__(self, tmp_path: Path, monkeypatch, frame: pd.DataFrame, config: dict):
        self.reports: list[tuple[int, str, dict]] = []

        def keep(bucket, prefix, local_dir, **kw):
            self.kept = tmp_path / "kept"
            shutil.copytree(local_dir, self.kept)

        monkeypatch.setattr(train_mod.pd, "read_parquet", lambda uri: frame)
        monkeypatch.setattr(train_mod.storage, "upload_dir", keep)
        self.ctx = TrainContext(
            run_id="run-1", config=config, dataset_uri="s3://d/dataset.parquet", output_uri="s3://t/run-1/results/",
            workdir=str(tmp_path / "work"), _heartbeat=lambda: None, _check_abort=lambda: None,
            _report=lambda epoch, split, metrics: self.reports.append((epoch, split, metrics)),
        )  # fmt: skip


@pytest.fixture
def train(tmp_path, monkeypatch):
    def _train(frame, config):
        run = Run(tmp_path / f"run{len(list(tmp_path.iterdir()))}", monkeypatch, frame, config)
        return train_mod.train(run.ctx), run

    return _train


# -- Compile and form --------------------------------------------------------------------------


def test_both_tasks_are_trainable_and_scikit_learn_is_their_backend():
    for task in (CLUSTERING, ANOMALY):
        assert trainable_backends(task) == [SklearnBackend]
        assert task.id in SklearnBackend.default_for


def test_clustering_needs_no_labels():
    config = compile_(CLUSTERING, CLUSTER_TABLE)
    assert (config["task"], config["model"], config["labelColumn"], config["outputName"]) == (
        "cluster", "kmeans", None, "cluster",
    )  # fmt: skip
    assert config["inputColumns"] == ["x1", "x2"] and config["params"] == {"nClusters": 3}
    assert compile_(CLUSTERING, CLUSTER_TABLE, n_clusters=5)["params"] == {"nClusters": 5}


def test_anomaly_detection_remembers_which_class_means_anomaly():
    config = compile_(ANOMALY, ANOMALY_TABLE)
    assert (config["task"], config["labelColumn"], config["positiveClass"]) == ("anomaly", "anomaly", "anomaly")
    assert config["params"] == {}
    renamed = SnapshotContext(columns=ANOMALY_TABLE.columns, label_class_names=["ok", "odd"])
    assert compile_(ANOMALY, renamed)["positiveClass"] is None
    lof = compile_(ANOMALY, ANOMALY_TABLE, model_id="local_outlier_factor", contamination=0.05)
    assert lof["params"] == {"contamination": 0.05, "nNeighbors": 20}


def test_the_form_offers_each_task_its_own_knobs():
    clustering = {s.name for s in hyperparameter_specs(CLUSTERING)}
    anomaly = {s.name for s in hyperparameter_specs(ANOMALY)}
    assert clustering == {"nClusters", "seed"}
    assert anomaly == {"contamination", "nEstimators", "nNeighbors", "seed"}
    for task in (CLUSTERING, ANOMALY):
        SklearnHyperparameters.model_validate({s.name: s.default for s in hyperparameter_specs(task)})


# -- Clustering --------------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["kmeans", "gaussian_mixture"])
def test_clustering_finds_the_groups_and_serves_them(train, model_id):
    frame = blobs()
    model, run = train(frame, compile_(CLUSTERING, CLUSTER_TABLE, model_id=model_id, seed=0))
    assigned = model.predict(frame[["x1", "x2"]])["cluster_predictions"]
    # Each group lands in one cluster of its own.
    assert pd.crosstab(frame["group"], assigned).gt(0).sum(axis=1).tolist() == [1, 1, 1]
    assert assigned.nunique() == 3
    assert [(e, s) for e, s, _ in run.reports] == [(1, "train"), (1, "validation")]
    assert all({"loss", "silhouette"} <= set(m) and m["silhouette"] > 0.7 for _, _, m in run.reports)
    meta = json.loads((run.kept / "names.json").read_text())
    assert meta["names"] == ["0", "1", "2"]
    assert meta["affinity"] == ("probability" if model_id == "gaussian_mixture" else "negative_distance")

    loaded = SklearnBackend.load(str(run.kept))
    row = frame[["x1", "x2"]].iloc[[1]]
    output = loaded.to_output(loaded.predict(row), top_k=2)
    assert output["kind"] == "cluster" and output["cluster"] == assigned.iloc[1] and len(output["scores"]) == 2
    assert output["scores"][0]["label"] == output["cluster"]
    golden = loaded.golden_prediction(loaded.predict(row))
    assert list(golden)[0] == output["cluster"] and len(golden) == 3
    assert loaded.output.kind == "cluster" and loaded.output.labels is None


def test_a_clustering_report_describes_the_clusters(train):
    frame = blobs()
    model, _ = train(frame, compile_(CLUSTERING, CLUSTER_TABLE, seed=0))
    result = SklearnBackend.evaluate(model, frame, "split", C.ITEM_ID_COLUMN_NAME)
    report = result.report
    assert (report["kind"], report["split"], report["outputFeature"]) == ("clustering", "test", "cluster")
    assert report["overall"]["silhouette"] > 0.7 and report["overall"]["daviesBouldin"] < 0.5
    assert sum(c["size"] for c in report["clusters"]) == report["rowCount"] == int((frame["split"] == "test").sum())
    assert C.ITEM_ID_COLUMN_NAME in result.predictions.columns
    assert score_from_overall(report["overall"], None, "test").metric == "silhouette"


def test_too_few_rows_for_the_clusters_is_refused(train):
    frame = blobs().head(6)
    with pytest.raises(ConfigError, match="fewer than the 10 clusters"):
        train(frame, compile_(CLUSTERING, CLUSTER_TABLE, n_clusters=10))


# -- Anomaly detection -------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["isolation_forest", "local_outlier_factor"])
def test_anomalies_are_flagged_and_labels_only_score_the_model(train, model_id):
    frame = outliers()
    model, run = train(frame, compile_(ANOMALY, ANOMALY_TABLE, model_id=model_id, seed=0))
    predictions = model.predict(frame[["x1", "x2"]])
    far = frame["anomaly"] == "anomaly"
    assert (predictions.loc[far, "anomaly_predictions"] == "anomaly").all()
    # With no expected share given, the model's own threshold is used; the isolation forest's flags a fifth of plain
    # Gaussian rows, which is scikit-learn's behaviour (the test below shows an expected share tightening it).
    assert (predictions.loc[~far, "anomaly_predictions"] == "anomaly").mean() < 0.3
    assert all({"loss", "anomaly_rate"} <= set(m) for _, _, m in run.reports)
    # No label column reaches the model: the same predictions come out of a frame with only the features.
    loaded = SklearnBackend.load(str(run.kept))
    row = pd.DataFrame({"x1": [9.0], "x2": [-9.0]})
    output = loaded.to_output(loaded.predict(row))
    assert output["kind"] == "anomaly" and output["isAnomaly"] and output["score"] > output["threshold"] == 0.0
    assert loaded.golden_prediction(loaded.predict(row)) == {"anomalyScore": output["score"]}

    report = SklearnBackend.evaluate(model, frame, "split", C.ITEM_ID_COLUMN_NAME).report
    assert report["kind"] == "anomaly" and report["labelled"]["anomalies"] == 12
    assert report["overall"]["rocAuc"] == 1.0 and report["overall"]["recall"] == 1.0
    assert score_from_overall(report["overall"], None, report["split"]).metric == "rocAuc"


def test_an_expected_share_sets_where_the_line_is_drawn(train):
    frame = outliers()
    model, _ = train(frame, compile_(ANOMALY, ANOMALY_TABLE, contamination=0.05, seed=0))
    train_rows = frame[frame["split"] == "train"][["x1", "x2"]]
    assert (model.predict(train_rows)["anomaly_predictions"] == "anomaly").mean() == pytest.approx(0.05, abs=0.02)


def test_without_labels_the_report_says_only_what_is_flagged(train):
    frame = outliers(labelled=False)
    model, _ = train(frame, compile_(ANOMALY, ANOMALY_TABLE, seed=0))
    report = SklearnBackend.evaluate(model, frame, "split", C.ITEM_ID_COLUMN_NAME).report
    assert set(report["overall"]) == {"flaggedShare", "meanScore"} and report["labelled"]["rows"] == 0
    assert score_from_overall(report["overall"], None, "test") is None


def test_labelled_anomalies_in_the_train_split_do_not_teach_the_model(train):
    frame = outliers()
    relabelled = frame.assign(anomaly=np.where(frame.index % 3 == 0, "anomaly", "normal"))
    config = compile_(ANOMALY, ANOMALY_TABLE, seed=0)
    first, _ = train(frame, config)
    second, _ = train(relabelled, config)
    x = frame[["x1", "x2"]]
    assert np.allclose(first.predict(x)["anomaly_score"], second.predict(x)["anomaly_score"])


# -- The metrics match scikit-learn's ----------------------------------------------------------


def test_cluster_metrics_match_scikit_learn():
    from sklearn import metrics

    rng = np.random.default_rng(3)
    x = rng.normal(size=(150, 4))
    labels = rng.integers(0, 4, 150)
    labels[0] = 7  # a cluster of one, whose silhouette is 0
    assert silhouette(x, labels) == pytest.approx(metrics.silhouette_score(x, labels))
    assert davies_bouldin(x, labels) == pytest.approx(metrics.davies_bouldin_score(x, labels))
    assert calinski_harabasz(x, labels) == pytest.approx(metrics.calinski_harabasz_score(x, labels))
    assert silhouette(x, np.zeros(150)) is None


def test_ranking_metrics_match_scikit_learn_with_ties():
    from sklearn import metrics

    rng = np.random.default_rng(4)
    truth = rng.integers(0, 2, 200).astype(bool)
    score = np.round(rng.normal(size=200) + truth, 1)  # rounded, so many scores tie
    assert roc_auc(truth, score) == pytest.approx(metrics.roc_auc_score(truth, score))
    assert average_precision(truth, score) == pytest.approx(metrics.average_precision_score(truth, score))
    assert roc_auc(np.ones(5, dtype=bool), np.arange(5.0)) is None
