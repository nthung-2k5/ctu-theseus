"""README generation for export bundles.

Plain string building rather than a file template: the content genuinely branches on the kind of
bundle, and this is interpolation, not a templating language. Per-format facts (dependencies, run
commands) live on the export format classes and are passed in as `info`.
"""

from dataclasses import dataclass
from typing import Any

LIMITATION_FULL = (
    "Implements preprocessing for **image classification/regression** and **tables** (number and text columns). "
    "For other input types, `preprocessing.json` still has the exact parameters the platform used "
    "(`inputs[0].imageSize`); the client raises a clear error rather than silently producing wrong "
    "predictions. Adapt the client's preprocessing method for your input type."
)


def table_limitation(call: str) -> str:
    """A table classifier or regressor, for a client whose method for a row is `call`."""
    return (
        f'A table: `{call}({{column: value, ...}})` takes one row, a number for a number column (`type: "number"` '
        'in `preprocessing.json`) and text for a text column (`type: "string"`), and returns `{class: probability}` '
        "or, for a regressor, `{value}`. A missing number is NaN and a missing or blank text is `missing`; a number "
        'given to a text column is spelled as the platform stored it (7.0 as "7"), so it matches the categories the '
        "model learned. Imputation, scaling and the encoding of text columns are inside the model, so give it raw "
        "values."
    )


TABLE_LIMITATION = table_limitation("predict")
TABLE_APP_LIMITATION = (
    "A table: the app shows a field per column (`inputs` in `preprocessing.json`): type a number into a number "
    "column, text into a text column, or leave a field blank when the value is unknown, as training did. It shows "
    "the class probabilities or, for a regressor, the predicted value."
)
# A scikit-learn text model: TF-IDF inside the graph, which onnxruntime's own operators run.
RAW_TEXT_LIMITATION = (
    "Text classification with a scikit-learn model: the graph does the tokenising and the TF-IDF itself, with "
    "onnxruntime's `com.microsoft.Tokenizer` operator, so the client gives it the raw text as a `[1, 1]` string "
    "tensor (`inputs[0].textInput` in `preprocessing.json`). Only an onnxruntime build that has that operator can "
    "run it: the full CPU builds do, a reduced mobile build may not."
)
RAW_TEXT_APP_LIMITATION = (
    "Text classification with a scikit-learn model: type or paste a text; the model tokenises it itself with "
    "onnxruntime's `com.microsoft.Tokenizer` operator, which a reduced mobile build of onnxruntime may not have."
)
LIMITATION_IMAGE_ONLY = (
    "Only implements preprocessing for **image classification** inputs today. For other input types, "
    "`preprocessing.json` still has the exact parameters the platform used (`inputs[0].imageSize`); the "
    "client raises a clear error rather than silently producing wrong predictions. Adapt the client's "
    "preprocessing method for your input type."
)


def cluster_limitation(call: str) -> str:
    """Clustering, for a client whose method for a row is `call`."""
    return (
        f"Clustering of a table: `{call}({{column: value, ...}})` returns `{{cluster: affinity}}`, the highest being "
        'the closest cluster, with clusters named "0" to "k-1" as the model numbers them. `outputs[0].affinity` in '
        "`preprocessing.json` says what the number is: a probability (Gaussian mixture) or minus the distance to the "
        "cluster's centre (k-means). Imputation and scaling are inside the model, so give it raw numbers; a missing "
        "value is NaN."
    )


def anomaly_limitation(call: str, result: str = "{anomalyScore, isAnomaly}") -> str:
    """Anomaly detection, for a client whose method for a row is `call`."""
    return (
        f"Anomaly detection on a table: `{call}({{column: value, ...}})` returns `{result}`; a score above "
        "`outputs[0].threshold` in `preprocessing.json` is an anomaly, and a higher score is more unusual. Scores "
        "compare only within this model. Imputation and scaling are inside the model, so give it raw numbers; a "
        "missing value is NaN."
    )


CLUSTER_LIMITATION = cluster_limitation("predict")
ANOMALY_LIMITATION = anomaly_limitation("predict")
CLUSTER_APP_LIMITATION = (
    "Clustering of a table: fill in a field per column (blank when unknown); the app lists the clusters closest "
    'first, named "0" to "k-1" as the model numbers them, with their affinity (`outputs[0].affinity` in '
    "`preprocessing.json`: a probability, or minus the distance to the cluster's centre)."
)
ANOMALY_APP_LIMITATION = (
    "Anomaly detection on a table: fill in a field per column (blank when unknown); the app shows the anomaly score, "
    "higher being more unusual, and whether it is above `outputs[0].threshold` in `preprocessing.json`."
)
# For a devkit whose client implements object detection (see `formats/_kits.client_kind`).
DETECTION_LIMITATION = (
    "Object detection: the client returns the boxes found as `{label, confidence, box: {x, y, w, h}}`, most "
    "confident first; `box` is the top-left corner and size as fractions (0..1) of the image. The model returns every "
    "candidate box, so the client applies the confidence filter, per-class non-maximum suppression and undoes the "
    "letterbox (`outputs[0].yoloOutput`, `inputs[0].imageResize` in `preprocessing.json`). The platform's own "
    "prediction runs Ultralytics on the original weights, which letterboxes a little differently, so the verify "
    "script compares confident boxes by overlap rather than for equal numbers."
)
# For a client that implements audio classification (see `formats/_kits.client_kind`).
AUDIO_LIMITATION = (
    "Audio classification: the model takes a log-mel spectrogram, not a waveform. The client decodes a **WAV** file, "
    "averages its channels, resamples it, cuts `inputs[0].audioSpectrogram.windowsPerAudio` windows, makes a "
    "spectrogram of each, scores each and averages the windows' probabilities, all as `audioSpectrogram` in "
    "`preprocessing.json` spells out. A client that rounds a little differently, or another decoder for a compressed "
    "format, can move a score by a small amount. Only a model trained by the PyTorch backend carries that recipe."
)
AUDIO_APP_LIMITATION = (
    "Audio classification: the app decodes a **WAV** file you pick, makes the log-mel spectrograms described by "
    "`inputs[0].audioSpectrogram` in `preprocessing.json`, scores each window and averages the probabilities. Only a "
    "model trained by the PyTorch backend carries that recipe."
)
# For a client that implements text classification with the word-id recipe.
TEXT_LIMITATION = (
    "Text classification: the model takes word ids, not text. `predict` is given the text itself (a string, not a "
    "file), lower-cases the ASCII letters A-Z, cuts it into tokens at the separators listed in "
    "`inputs[0].textTokens.separatorRanges`, looks each token up in `textTokens.vocabulary` (an unknown word is "
    "`unknownId`), keeps the first `maxTokens` and pads the rest. The vocabulary was built from the training texts "
    "only. Words are matched exactly (no Unicode normalisation, no case folding beyond A-Z), so text in a different "
    "form than the training texts (decomposed accents) reads as unknown words. Only a model trained by the PyTorch "
    "backend carries that recipe."
)
TEXT_APP_LIMITATION = (
    "Text classification: type or paste a text; the app splits it into words and looks them up in the vocabulary in "
    "`inputs[0].textTokens` of `preprocessing.json` (exact match, ASCII letters lower-cased), and scores the ids. "
    "Only a model trained by the PyTorch backend carries that recipe."
)
# For a client that implements text classification with a Hugging Face model's own tokenizer.
HF_TEXT_LIMITATION = (
    "Text classification with a fine-tuned Hugging Face transformer: the model takes token ids from its own "
    "tokenizer, not text. `predict` is given the text itself (a string, not a file) and runs that tokenizer "
    "(`tokenizer.json`, named by `inputs[0].hfTokenizer.tokenizerFile`) with the Hugging Face `tokenizers` package, "
    "cutting at `maxTokens` and padding with `padId`; the model derives its attention mask from the padding. The "
    "tokenizer is the one the model was published with, so its normalisation and vocabulary are not this "
    "platform's. Only a model trained by the PyTorch backend carries that recipe."
)
HF_TEXT_OTHER_LIMITATION = (
    "This model is a fine-tuned Hugging Face transformer: it takes token ids made by its own tokenizer, which this "
    "client does not implement. The tokenizer ships as `tokenizer.json` (named by "
    "`inputs[0].hfTokenizer.tokenizerFile` in `preprocessing.json`, with `maxTokens`, `padId` and `padToken`): run it "
    "with any Hugging Face `tokenizers` binding, truncating and padding as `hfTokenizer.run` says, and feed the ids to "
    "the model. The client raises a clear error rather than guessing."
)


# For a client that implements token classification (a tag for every word).
def tags_limitation(call: str) -> str:
    """For a client that implements token classification with the word-id recipe; `call` is its method's name."""
    return (
        f"Token classification: the model gives one tag per word. `{call}` is given the text itself (a string, not a "
        "file), splits it into words at the whitespace listed in `inputs[0].tagWords.whitespaceRanges` (what Python's "
        "`str.split()` cuts at), looks each of the first `tagWords.maxTokens` words up in `tagWords.vocabulary` (ASCII "
        "capitals lower-cased, an unknown word is `unknownId`), pads the rest and returns `[{token, tag, confidence}]`, "
        "one per word. A word past `maxTokens` was not read and gets `tagWords.fallbackTag`. The vocabulary was built "
        "from the training texts only. Only a model trained by the PyTorch backend carries that recipe."
    )


TAGS_LIMITATION = tags_limitation("predict")
TAGS_APP_LIMITATION = (
    "Token classification: type or paste a text; the app splits it into words at the whitespace in "
    "`inputs[0].tagWords.whitespaceRanges` of `preprocessing.json`, looks each word up in the vocabulary (ASCII "
    "capitals lower-cased, exact match) and shows the tag the model gives every word. A word past `maxTokens` was "
    "not read and gets `tagWords.fallbackTag`. Only a model trained by the PyTorch backend carries that recipe."
)
HF_TAGS_LIMITATION = (
    "Token classification with a fine-tuned Hugging Face transformer: the model gives one tag per word. `predict` is "
    "given the text itself (a string, not a file), splits it into words at whitespace, joins them with single spaces "
    "and runs the model's own tokenizer on that (`tokenizer.json`, named by `inputs[0].hfTokenizer.tokenizerFile`) with "
    "the Hugging Face `tokenizers` package, cutting at `maxTokens` and padding with `padId`. The model scores every "
    "token; a word takes the tag of the first token that covers it (`inputs[0].hfTokenizer.tags` says how the "
    "tokenizer's offsets find it), and returns `[{token, tag, confidence}]`, one per word. A word that no token covers "
    "was not read and gets `hfTokenizer.fallbackTag`. The tokenizer is the one the model was published with, so its "
    "normalisation and vocabulary are not this platform's. Only a model trained by the PyTorch backend carries that "
    "recipe."
)
HF_TAGS_OTHER_LIMITATION = (
    "This model is a fine-tuned Hugging Face transformer that tags every word of a text, which this client does not "
    "implement. `preprocessing.json` has the whole recipe (`inputs[0].hfTokenizer`, recipe `hf_word_tokens_v1`: split "
    "at whitespace, join with single spaces, run the tokenizer in `tokenizer.json` with the offsets enabled, and give "
    "each word the tag of the first token that covers it; the graph returns `[batch, maxTokens, tags]` logits, the "
    "tags being `outputs[0].classes`). The client raises a clear error rather than guessing."
)


APP_LIMITATION = (
    "Only implements preprocessing for **image classification** inputs today. `preprocessing.json` still has the "
    "exact parameters the platform used (`inputs[0].imageSize`) for other input types; adapt the client code for "
    "your input type."
)


@dataclass
class ReadmeVars:
    run_name: str
    task_label: str
    format: str  # the export format's display label
    artifact: str  # model file name inside the bundle, e.g. model.onnx
    has_verify: bool
    # What the client does: "standard", "table", "cluster", "anomaly", "detection", "video", "audio", "text",
    # "raw_text", "hf_text", "tags" or "hf_tags" (see BundleContext.kind).
    kind: str = "standard"
    # The ids of the snapshot preprocessing ops in `datasetPreprocessing`, in order.
    dataset_ops: tuple[str, ...] = ()


_JPEG_NOTE = (
    "\nThe platform stored a preprocessed JPEG image as a JPEG again, and only the Python client repeats that last "
    "step, so with a JPEG input another client's pixels, and therefore its scores, can differ slightly.\n"
)


def _dataset_section(v: ReadmeVars, *, bare: bool = False) -> str:
    if not v.dataset_ops:
        return ""
    who = (
        "Code you write around the model must apply these steps, in this order, to a raw input before the model's own "
        "recipe."
        if bare
        else "The client applies these steps to every input before the model's own recipe, so give it raw files and "
        "values: preprocessing them yourself would apply it twice."
    )
    return (
        "\n## Dataset preprocessing\n\nThe training snapshot was built with preprocessing "
        f"({', '.join(f'`{op}`' for op in v.dataset_ops)}). `preprocessing.json` lists the steps, with the values "
        f"fitted on the training split, under `datasetPreprocessing`. {who}\n"
    ) + (_JPEG_NOTE if any(op.startswith("image_") for op in v.dataset_ops) else "")


def _header(v: ReadmeVars) -> str:
    return f"# {v.run_name}\n\nExported from OmniTrain: task **{v.task_label}**, format **{v.format}**.\n"


def model_readme(v: ReadmeVars) -> str:
    return f"""{_header(v)}
## Contents

- `{v.artifact}`: the trained model artifact.
- `preprocessing.json`: the exact preprocessing applied at training time (image resize/normalize, tokenizer params, ...) and, for classification outputs, the class list in the model's internal index order.
- `labels.txt`: one class name per line, in the same order as `preprocessing.json`'s output classes (if this is a classification task).

This is the bare artifact only, with no client code. `preprocessing.json` has everything needed to reconstruct the input pipeline yourself; see the devkit export formats for a working reference implementation.
{_dataset_section(v, bare=True)}"""


def app_readme(v: ReadmeVars, info: dict[str, Any]) -> str:
    info = {**info, **info.get("kinds", {}).get(v.kind, {})}
    verify = ""
    if v.has_verify:
        verify = (
            "\n## Verify\n\nThis bundle includes one real test-split sample and the platform's own prediction "
            f"for it (`expected.json`). {info['verify_note']} It confirms this app's own preprocessing "
            "reproduces that prediction within tolerance: the only proof in this bundle that its "
            "re-implementation of the platform's preprocessing is correct.\n"
        )
    return f"""{_header(v)}
A {info["label"]}: runs fully on-device (or in-browser), no server involved.

## Limitation

{info.get("limitation", APP_LIMITATION)}
{_dataset_section(v)}
## Quick start

```bash
{info["setup_cmd"]}
```

{info["run_cmd"]}
{verify}"""


def devkit_readme(v: ReadmeVars, info: dict[str, Any]) -> str:
    # A format that implements a kind beyond classification/regression says what differs for it under `kinds`.
    info = {**info, **info.get("kinds", {}).get(v.kind, {})}
    contents_extra = ", `expected.json`, `sample/`" if v.has_verify else ""
    note = f"\n{info['note']}\n" if info.get("note") else ""
    verify = ""
    if v.has_verify:
        verify = (
            "\n## Verify\n\nThis bundle includes one real test-split sample and the platform's own prediction "
            f"for it (`expected.json`). Run:\n\n```bash\n{info['verify_cmd']}\n```\n\n"
            "to confirm this client's preprocessing reproduces that prediction within tolerance.\n"
        )
    return f"""{_header(v)}
Generated {info["label"]} inference client: wraps the ONNX model with the same preprocessing/postprocessing used at training time (see `preprocessing.json`). Ships as **source only**, with no project or build file, so you can drop it straight into an existing project.

## Contents

{info["files"]}, `preprocessing.json`, `labels.txt`{contents_extra}.

## Limitation

{info["limitation"]}
{_dataset_section(v)}
## Dependencies

```
{info["dependencies"]}
```
{note}
## Quick start

```bash
{info["run_cmd"]}
```
{verify}"""
