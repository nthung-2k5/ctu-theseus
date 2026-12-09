import html
import json

from omnitrain.plugins.export.common import render, template
from omnitrain.plugins.export.formats._kits import ANOMALY, AUDIO, CLUSTER, DETECTION, STANDARD, AppFormat
from omnitrain.plugins.export.formats.base import BundleContext
from omnitrain.plugins.export.readme import (
    ANOMALY_APP_LIMITATION,
    AUDIO_APP_LIMITATION,
    CLUSTER_APP_LIMITATION,
    DETECTION_LIMITATION,
    HF_TAGS_OTHER_LIMITATION,
    HF_TEXT_OTHER_LIMITATION,
    RAW_TEXT_APP_LIMITATION,
    TABLE_APP_LIMITATION,
    TAGS_APP_LIMITATION,
    TEXT_APP_LIMITATION,
)


class PwaApp(AppFormat):
    id = "pwa_app"
    label = "Progressive Web App"
    description = "An installable in-browser app running the ONNX model on-device. No server."
    order = 10
    handles = frozenset({STANDARD, DETECTION, AUDIO, CLUSTER, ANOMALY})
    readme_info = {
        "label": "Progressive Web App",
        "runs": "runs fully in the browser, on the device",
        "setup_cmd": "python -m http.server 8000   # or: npx serve .",
        "run_note": 'Open http://localhost:8000 in a browser, then use the browser\'s "Install" prompt.',
        "verify_note": 'Use the "Run built-in self-check" button on the page.',
        "kinds": {
            "detection": {"limitation": DETECTION_LIMITATION},
            "audio": {"limitation": AUDIO_APP_LIMITATION},
            "hf_text": {"limitation": HF_TEXT_OTHER_LIMITATION},
            "tags": {"limitation": TAGS_APP_LIMITATION},
            "hf_tags": {"limitation": HF_TAGS_OTHER_LIMITATION},
            "text": {"limitation": TEXT_APP_LIMITATION},
            "raw_text": {"limitation": RAW_TEXT_APP_LIMITATION},
            "table": {"limitation": TABLE_APP_LIMITATION},
            "cluster": {"limitation": CLUSTER_APP_LIMITATION},
            "anomaly": {"limitation": ANOMALY_APP_LIMITATION},
        },
    }

    @classmethod
    def assemble(cls, ctx: BundleContext) -> None:
        variables = {"RUN_NAME": ctx.run_name, "TASK": ctx.task_label}
        # The run name is the user's own text, and the page may be served publicly (a hosted app), so it is escaped
        # for each file it lands in: HTML for the page, a JSON string for the manifest.
        html_vars = {k: html.escape(v) for k, v in variables.items()}
        json_vars = {k: json.dumps(v, ensure_ascii=False)[1:-1] for k, v in variables.items()}
        # Fetched relative to index.html at runtime, so root placement is correct.
        ctx.place_model()
        ctx.place_golden()
        ctx.add("index.html", render(template("pwa/index.html.tmpl"), html_vars))
        ctx.add("app.js", template("pwa/app.js"))
        ctx.add("dataset_ops.js", template("pwa/dataset_ops.js"))
        ctx.add("sw.js", template("pwa/sw.js"))
        ctx.add("manifest.webmanifest", render(template("pwa/manifest.webmanifest.tmpl"), json_vars))
        ctx.add("icon.svg", template("pwa/icon.svg"))
        ctx.add("style.css", template("pwa/style.css"))
        ctx.add("README.md", cls.readme(ctx))
