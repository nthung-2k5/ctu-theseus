from omnitrain.tasks.base import AnnotationSpec, ItemSpec
from omnitrain.tasks.builtin._common import (
    AUDIO_MIME,
    AUDIO_PATH,
    ClassificationTask,
    PlannedTask,
    col,
)


class AudioClassification(ClassificationTask):
    id = "audio_classification"
    label = "Audio Classification"
    modality = "audio"
    status = "stable"
    order = 50
    item_spec = ItemSpec(payload="file", accept=AUDIO_MIME)
    source_column = col(AUDIO_PATH, "storage_uri")


class AudioSegmentation(PlannedTask):
    id = "audio_segmentation"
    label = "Audio Segmentation"
    modality = "audio"
    order = 170
    annotation = AnnotationSpec(type="segmentation_mask", requires_label_classes=True)
