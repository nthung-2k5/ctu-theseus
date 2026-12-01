from omnitrain.tasks.base import AnnotationSpec, Task, TaskOutput
from omnitrain.tasks.builtin._common import CLASS, CLASSIFY, RECORD, SPLIT, col


class TabularClassification(Task):
    id = "tabular_classification"
    label = "Tabular Classification"
    modality = "tabular"
    status = "stable"
    order = 30
    item_spec = RECORD
    annotation = CLASSIFY
    columns = [col(CLASS, "label"), col(SPLIT, "split")]
    output = TaskOutput(column=CLASS, kind="classification")


class TabularRegression(Task):
    id = "tabular_regression"
    label = "Tabular Regression"
    modality = "tabular"
    status = "stable"
    order = 40
    item_spec = RECORD
    annotation = AnnotationSpec(type="classification", requires_label_classes=False)
    columns = [col("target", "label"), col(SPLIT, "split")]
    output = TaskOutput(column="target", kind="regression")


class TabularClustering(Task):
    """Unsupervised: rows are grouped by their features alone. There is nothing to label."""

    id = "tabular_clustering"
    label = "Tabular Clustering"
    modality = "tabular"
    order = 180
    item_spec = RECORD
    annotation = AnnotationSpec(type="classification", requires_label_classes=False, labels="none")
    # The feature columns are the dataset's own, so the snapshot builder derives them; there is no label column.
    columns = [col(SPLIT, "split")]
    output = TaskOutput(column="cluster", kind="cluster")


class TabularAnomalyDetection(Task):
    """Unsupervised: a model learns what ordinary rows look like. Rows labelled "normal" or "anomaly" are optional and
    only score the model; training never reads them."""

    id = "tabular_anomaly_detection"
    label = "Tabular Anomaly Detection"
    modality = "tabular"
    order = 190
    item_spec = RECORD
    annotation = AnnotationSpec(
        type="classification", requires_label_classes=True, labels="optional", default_classes=["normal", "anomaly"]
    )
    columns = [col("anomaly", "label"), col(SPLIT, "split")]
    output = TaskOutput(column="anomaly", kind="anomaly")
