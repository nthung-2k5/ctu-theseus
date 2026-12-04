"""The scikit-learn half of training: read the snapshot, fit once, report, upload.

A fit has no epochs, so it is reported as epoch 1: the train and validation loss let `events/writer.py` mark that epoch
as the run's best. The loss is log loss for a classifier, mean squared error for a regressor, and for the unsupervised
tasks, lower meaning a better fit: inertia per row (k-means), negative mean log-likelihood (Gaussian mixture) and the
mean of `-score_samples` (anomaly detection). There is no abort check inside
`fit()`, which scikit-learn does not allow; the run is checked before and after it, and a fit takes seconds to minutes.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from opentelemetry import trace

from omnitrain.core import constants as C
from omnitrain.domain.clustering_report import silhouette
from omnitrain.plugins.backends.base import ConfigError, TrainContext
from omnitrain.plugins.backends.scikit import data, estimators, tasks
from omnitrain.plugins.backends.scikit.model import SklearnLoadedModel
from omnitrain.plugins.backends.scikit.model import load as load_model
from omnitrain.services import storage

tracer = trace.get_tracer("omnitrain")


def _scores(estimator: Any, split: data.Split, kind: str) -> dict[str, float]:
    """Loss and the headline metric of a fitted model on one split. A class the model never saw in training cannot be
    scored, so those rows are left out of a classifier's numbers."""
    from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error, r2_score

    if kind == "cluster":
        # KMeans.score is minus the inertia (summed); GaussianMixture.score is the mean log-likelihood.
        rows = len(split) if estimators.final_estimator(estimator).__class__.__name__ == "KMeans" else 1
        scores = {"loss": float(-estimator.score(split.x) / rows)}
        value = silhouette(estimator[:-1].transform(split.x), estimator.predict(split.x))
        if value is not None:
            scores["silhouette"] = value
        return scores

    if kind == "anomaly":
        return {
            "loss": float(-estimator.score_samples(split.x).mean()),
            "anomaly_rate": float((estimator.predict(split.x) == -1).mean()),
        }

    if kind == "regress":
        predicted = estimator.predict(split.x)
        scores = {
            "loss": float(mean_squared_error(split.y, predicted)),
            "mean_absolute_error": float(mean_absolute_error(split.y, predicted)),
        }
        if len(split) > 1:
            scores["r2"] = float(r2_score(split.y, predicted))
        return scores

    classes = list(estimators.final_estimator(estimator).classes_)
    known = split.y.isin(classes).to_numpy()
    if not known.any():
        return {}
    x = split.x[known]
    y = split.y[known]
    probabilities = estimator.predict_proba(x)
    return {
        "loss": float(log_loss(y, probabilities, labels=classes)),
        "accuracy": float(accuracy_score(y, estimator.predict(x))),
    }


def train(run: TrainContext) -> SklearnLoadedModel:
    cfg = run.config
    workdir = Path(run.workdir)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    try:
        df = pd.read_parquet(run.dataset_uri)
        run.heartbeat()
        if "text" not in cfg:
            # Which columns are text is the snapshot's to say (services/snapshot.scalar_column_type); it is kept with
            # the model, so serving and the export encode exactly the columns it was trained to encode.
            cfg = {**cfg, "textColumns": data.text_columns(df, cfg["inputColumns"])}
        splits = data.prepare(df, cfg, C.SPLIT_COLUMN_NAME)
        train_split = splits["train"]
        kind: str = cfg["task"]
        if len(train_split) == 0:
            needed = "rows" if kind in ("cluster", "anomaly") else "labelled rows"
            raise ConfigError(f"The train split has no {needed}, which scikit-learn needs to fit a model")
        if kind == "cluster" and len(train_split) < cfg["params"]["nClusters"]:
            raise ConfigError(
                f"The train split has {len(train_split)} rows, fewer than the {cfg['params']['nClusters']} clusters"
            )
        if kind == "anomaly" and len(train_split) < 2:
            raise ConfigError("Anomaly detection needs at least two training rows")
        if kind == "classify" and train_split.y.nunique() < 2:
            raise ConfigError("The train split has only one class, so there is nothing to tell apart")
        run.check_abort()

        estimator = estimators.build_estimator(cfg)
        with tracer.start_as_current_span("sklearn.fit"):
            if kind in ("cluster", "anomaly"):
                estimator.fit(train_split.x)  # labels, where there are any, never reach the model
            else:
                estimator.fit(train_split.x, train_split.y.to_numpy() if kind == "regress" else train_split.y)
        run.check_abort()

        for name in ("train", "validation"):
            if len(splits[name]):
                scores = _scores(estimator, splits[name], kind)
                if scores:
                    run.report(1, name, scores)

        meta: dict[str, Any] = {
            "schemaVersion": 1,
            "task": kind,
            "model": cfg["model"],
            "inputKind": "text" if "text" in cfg else "record",
            "inputColumns": cfg["inputColumns"],
            "textColumns": cfg.get("textColumns") or [],
            # Also the prediction frame's column prefix (see model.py).
            "outputName": cfg.get("outputName") or cfg["labelColumn"],
            # The model's own class order, from the fitted `classes_`. Index i of every probability list is names[i].
            "names": [str(c) for c in estimators.final_estimator(estimator).classes_] if kind == "classify" else [],
        }
        if kind == "cluster":
            # Cluster i is the i-th output of the graph; the names are just those positions.
            meta["names"] = [str(i) for i in range(cfg["params"]["nClusters"])]
            meta["affinity"] = "probability" if cfg["model"] == tasks.GAUSSIAN_MIXTURE else "negative_distance"
        if kind == "anomaly":
            # A score above this is an anomaly: the score is minus scikit-learn's decision function.
            meta["threshold"] = 0.0
            meta["positiveClass"] = cfg.get("positiveClass")
        stage = workdir / "upload"
        stage.mkdir()
        estimators.save(estimator, str(stage))
        (stage / estimators.METADATA_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        storage.upload_dir(C.BUCKET_TRAINING, storage.training_results_prefix(run.run_id), str(stage))

        # Loaded from what was just uploaded, so serving and evaluation see exactly the same files.
        return load_model(str(stage))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
