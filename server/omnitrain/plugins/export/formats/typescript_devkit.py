from omnitrain.plugins.export.formats._kits import ANOMALY, AUDIO, CLUSTER, DETECTION, STANDARD, DevkitFormat
from omnitrain.plugins.export.readme import (
    ANOMALY_LIMITATION,
    AUDIO_LIMITATION,
    CLUSTER_LIMITATION,
    DETECTION_LIMITATION,
    HF_TAGS_OTHER_LIMITATION,
    HF_TEXT_OTHER_LIMITATION,
    LIMITATION_FULL,
    RAW_TEXT_LIMITATION,
    TABLE_LIMITATION,
    TEXT_LIMITATION,
    tags_limitation,
)


class TypeScriptDevkit(DevkitFormat):
    id = "typescript_devkit"
    label = "TypeScript devkit (Bun)"
    description = "ONNX model plus a TypeScript inference client (onnxruntime-node), example and verify script."
    order = 20
    handles = frozenset({STANDARD, DETECTION, AUDIO, CLUSTER, ANOMALY})
    readme_info = {
        "label": "TypeScript (Bun)",
        "files": "`client.ts`, `dataset_ops.ts`, `example.ts`",
        "dependencies": "bun add onnxruntime-node sharp",
        "run_cmd": "bun example.ts <path-to-image>\nbun example.ts '{\"column\": value, ...}'   # tabular models",
        "verify_cmd": "bun verify.ts",
        "limitation": LIMITATION_FULL,
        "kinds": {
            "cluster": {"run_cmd": "bun example.ts '{\"column\": value, ...}'", "limitation": CLUSTER_LIMITATION},
            "anomaly": {"run_cmd": "bun example.ts '{\"column\": value, ...}'", "limitation": ANOMALY_LIMITATION},
            "audio": {"run_cmd": "bun example.ts <path-to-wav-file>", "limitation": AUDIO_LIMITATION},
            "hf_text": {"limitation": HF_TEXT_OTHER_LIMITATION},
            "tags": {
                "run_cmd": 'bun example.ts "<the text to tag>"   # one line per word: word, tag, confidence',
                "limitation": tags_limitation("predict"),
            },
            "hf_tags": {"limitation": HF_TAGS_OTHER_LIMITATION},
            "text": {"run_cmd": 'bun example.ts "<the text to classify>"', "limitation": TEXT_LIMITATION},
            "raw_text": {"run_cmd": 'bun example.ts "<the text to classify>"', "limitation": RAW_TEXT_LIMITATION},
            "table": {"run_cmd": "bun example.ts '{\"column\": value, ...}'", "limitation": TABLE_LIMITATION},
            "detection": {
                "run_cmd": "bun example.ts <path-to-image>   # one line per box: label, confidence, x y w h",
                "limitation": DETECTION_LIMITATION,
            },
        },
    }
    client_files = (
        ("client.ts", "typescript/client.ts.tmpl"),
        ("dataset_ops.ts", "typescript/dataset_ops.ts.tmpl"),
        ("example.ts", "typescript/example.ts.tmpl"),
    )
    verify_files = (("verify.ts", "typescript/verify.ts.tmpl"),)
