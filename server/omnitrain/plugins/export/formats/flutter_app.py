from omnitrain.plugins.export.common import dart_package_name, render, template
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


class FlutterApp(AppFormat):
    id = "flutter_app"
    label = "Flutter app"
    description = "A Flutter project running the ONNX model on-device (Android, iOS, desktop). No server."
    order = 20
    handles = frozenset({STANDARD, DETECTION, AUDIO, CLUSTER, ANOMALY})
    readme_info = {
        "label": "Flutter app",
        "runs": "runs fully on the device (Android, iOS, Windows, macOS or Linux)",
        # The bundle holds the app's code and assets but no platform folders: `flutter create .` adds them, for the
        # platforms you name, and leaves lib/, assets/ and pubspec.yaml as they are.
        "setup_cmd": (
            "flutter create --platforms=android,ios,windows .   # adds the platform folders; keeps lib/ and assets/\n"
            "flutter pub get"
        ),
        "run_note": (
            "Then `flutter run` (pick a device), or build an installable app: `flutter build apk` for Android, "
            "`flutter build ipa` for iOS (on a Mac, with an Apple developer account to sign it), "
            "`flutter build windows` for Windows. It does not run in a browser: the `onnxruntime` package it uses "
            "is native only, so use the PWA export for that."
        ),
        "verify_note": "Tap the checkmark icon in the app bar to run the built-in self-check screen.",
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
        # Flutter only reads files declared as pubspec assets, so the assets/ prefix is required.
        ctx.place_model("assets/")
        ctx.place_golden("assets/")
        ctx.add(
            "pubspec.yaml",
            render(
                template("flutter/pubspec.yaml.tmpl"),
                {**variables, "PACKAGE_NAME": dart_package_name(ctx.run_name)},
            ),
        )
        ctx.add("lib/main.dart", render(template("flutter/lib/main.dart.tmpl"), variables))
        ctx.add("lib/omnitrain_client.dart", template("flutter/lib/omnitrain_client.dart"))
        ctx.add("lib/dataset_ops.dart", template("flutter/lib/dataset_ops.dart"))
        ctx.add("README.md", cls.readme(ctx))
