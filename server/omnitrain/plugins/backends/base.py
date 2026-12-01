"""The trainer backend plugin base class.

To add a backend: create a package in omnitrain/plugins/backends/ with a subclass that sets `id`/`label`, a
`Hyperparameters` model, and implements `supports`/`models`/`compile`/`train`/`load`/`convert`.
Restart the backend; `GET /api/training-backends` returns it and the web renders its models and
hyperparameters, with no enum, migration or frontend change (beyond installing the plugin's own
optional dependency).

Heavy ML dependencies (torch, ultralytics, sklearn, ...) MUST NOT be imported at module level here or
in a subclass's own top-level module: listing installed backends (`backends.registry.list_backends()`)
imports every plugin package just to read `id`/`label`/`available()`, and the API process must be
importable without a GPU runtime present. Import heavy dependencies inside the classmethod bodies
that need them (see `omnitrain/plugins/backends/pytorch/__init__.py` for the pattern).

A backend may also accept bring-your-own models: declare the kinds it understands in
`custom_model_kinds(task)`, check an uploaded/referenced one in `validate_custom_model`, and honour the
`custom` argument of `compile`. A backend that does none of this simply offers no custom models.

Two invariants every backend must honor, carried over from the first version of this platform:

  * `OutputSpec.labels` (classification class names, in the model's OWN index order) must come
    from the trained model artifact, never from the `label_classes` Postgres table: Postgres has
    no idea what index order a training run assigned to each class, and guessing wrong silently
    mislabels every prediction.
  * A backend's `train()` reports a `validation`-split `loss` metric (lower is better) wherever it
    can: `events/writer.py` uses the lowest validation loss so far as a task-agnostic definition of
    a run's best epoch. A backend with nothing loss-like to report simply omits it; best_epoch then
    stays null.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from omnitrain.core.plugins import Registry
from omnitrain.domain.params import param_specs
from omnitrain.domain.predict import InferenceOutput
from omnitrain.domain.task_registry import SnapshotContext, TaskDescriptor
from omnitrain.schemas.common import ParamSpec

_registry: Registry["TrainerBackend"] = Registry("trainer backend", "omnitrain.plugins.backends")


class ConfigError(ValueError):
    """A user-correctable problem with the requested training configuration."""


MAX_SEED = 2**31 - 1


def seed_spec(group: str) -> ParamSpec:
    """The form field for `HyperparamsBase.seed`, so every backend offers it the same way. No default: unset
    means the backend's own."""
    return ParamSpec(
        name="seed", label="Random seed", type="int", group=group, default=None, min=0, max=MAX_SEED, step=1,
        description="Fixes the random choices training makes (starting weights, the order examples are shown in, "
        "random augmentation), so two runs with the same seed and settings are meant to give the same result. "
        "Leave it unset to use the trainer's own default.",
    )  # fmt: skip


LR_SCHEDULES = ("constant", "linear", "cosine")


def weight_decay_spec(group: str) -> ParamSpec:
    """The form field for `HyperparamsBase.weight_decay`. No default: unset means the trainer's own."""
    return ParamSpec(
        name="weightDecay", label="Weight decay", type="float", group=group, default=None, min=0, max=1, step=0.0001,
        description="Gently pulls every weight toward zero at each step, which keeps the model from leaning too "
        "hard on any one detail of the training examples. Small values (0.0001 to 0.05) are typical. Leave it "
        "unset to use the trainer's own default.",
    )  # fmt: skip


def lr_schedule_spec(group: str, choices: tuple[str, ...] = LR_SCHEDULES) -> ParamSpec:
    """The form field for `HyperparamsBase.lr_schedule`: how the learning rate changes over the run. A backend
    offers only the shapes it can really produce."""
    return ParamSpec(
        name="lrSchedule", label="Learning rate schedule", type="choice", group=group, default=None,
        choices=list(choices),
        description="How the learning rate changes while training. Constant keeps it fixed; linear lowers it "
        "steadily to zero by the last epoch; cosine lowers it slowly at first, then faster, then slowly again. "
        "Lowering it toward the end usually gives a slightly better and steadier result. Leave it unset to use "
        "the trainer's own default.",
    )  # fmt: skip


def warmup_spec(group: str) -> ParamSpec:
    """The form field for `HyperparamsBase.warmup_epochs`."""
    return ParamSpec(
        name="warmupEpochs", label="Warmup epochs", type="float", group=group, default=None, min=0, max=20, step=0.5,
        description="Starts with a tiny learning rate and raises it to the full value over this many epochs. "
        "Helps when training is unstable at the start, especially with a high learning rate or a large batch. "
        "0 means no warmup.",
    )  # fmt: skip


def grad_clip_spec(group: str) -> ParamSpec:
    """The form field for `HyperparamsBase.grad_clip_norm`."""
    return ParamSpec(
        name="gradClipNorm", label="Gradient clipping", type="float", group=group, default=None, min=0.01, max=100,
        step=0.1,
        description="Caps how large a single update can be, so one unusual batch cannot throw the model off. "
        "Smaller values are stricter; 1.0 is a common choice. Leave it unset for none (or the trainer's own).",
    )  # fmt: skip


def mixed_precision_spec(group: str, default: bool = False) -> ParamSpec:
    """The form field for `HyperparamsBase.mixed_precision`. A switch cannot show "unset", so `default` must be what
    the backend does when it is not asked (on for Ultralytics, off for the rest)."""
    return ParamSpec(
        name="mixedPrecision", label="Mixed precision", type="bool", group=group, default=default,
        description="Does most of the arithmetic in half precision on a GPU: faster and uses less memory, with "
        "almost no loss in quality. It has no effect without a GPU.",
    )  # fmt: skip


def refuse_unsupported(hp: "HyperparamsBase", backend: str, *names: str) -> None:
    """Raise `ConfigError` if any of the shared optimisation fields `names` is set. A backend whose framework cannot
    do one of them must say so rather than silently train without it (a sweep over it would measure nothing)."""
    for name in names:
        if getattr(hp, name) is not None:
            raise ConfigError(f"The {backend} backend does not support {to_camel(name)}")


class HyperparamsBase(BaseModel):
    """camelCase on the wire, unknown keys rejected. Every backend's `Hyperparameters` subclasses
    this, adding whatever extra knobs its own models support."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    # Model choice, from this backend's `models(task)` list. Defaults to the first when unset.
    model_id: str | None = None
    epochs: int | None = Field(default=None, gt=0, le=500)
    batch_size: int | Literal["auto"] | None = None
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    early_stop_patience: int | None = Field(default=None, ge=-1)
    # Seeds the framework's random number generators (see each `compile`). None leaves the framework's own default.
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    # The optimisation knobs shared by every backend. None leaves the framework's own default, so a stored run
    # that predates them compiles exactly as before. A backend that cannot honour one refuses it in `compile`
    # (never ignores it) and does not put it in its form.
    weight_decay: float | None = Field(default=None, ge=0, le=1)
    lr_schedule: Literal["constant", "linear", "cosine"] | None = None
    # Linear warmup from zero to the learning rate, in epochs (may be fractional).
    warmup_epochs: float | None = Field(default=None, ge=0, le=20)
    # Global gradient-norm ceiling.
    grad_clip_norm: float | None = Field(default=None, gt=0, le=100)
    mixed_precision: bool | None = None

    @field_validator("early_stop_patience")
    @classmethod
    def _patience_is_off_or_positive(cls, value: int | None) -> int | None:
        # -1 switches early stopping off; otherwise at least one epoch, which is what the form declares (min 1).
        # 0 used to slip through and meant different things per backend (stop at the first flat epoch, or never).
        if value is not None and value != -1 and value < 1:
            raise ValueError("must be -1 (early stopping off) or at least 1")
        return value


class ModelChoice(BaseModel):
    """One selectable model/architecture within a backend, for a given task."""

    id: str
    label: str
    description: str = ""
    pretrained: bool = False
    # Where it comes from: shipped with the backend, an admin's global custom model, or the requesting
    # user's own private one. Custom models use the id "custom:{uuid}".
    source: Literal["builtin", "global", "private"] = "builtin"
    # The custom-model kind (`CustomModelKind.id`); None for a built-in.
    kind: str | None = None


class CustomModelKind(BaseModel):
    """One sort of bring-your-own model a backend can train on, for a task (e.g. a Hugging Face
    transformer for text classification). Shown in the "add a model" form and used to validate it."""

    id: str
    label: str
    description: str = ""
    modality: str
    # Where its weights may come from: a Hub reference, an uploaded bundle, or both.
    source_kinds: list[str]
    status: Literal["stable", "experimental"] = "stable"
    # None when this kind can be used right now, else a user-facing reason (e.g. an optional
    # dependency that is not installed).
    unavailable_reason: str | None = None
    # False for a kind whose framework fetches its own weights by name at train/load time, so there are
    # no files to pin, download or put at `CustomModelRef.local_path`. It then gives up the revision pin.
    materialize: bool = True


class CustomModelRef(BaseModel):
    """A resolved bring-your-own model, as handed to `TrainerBackend.compile` and `validate_custom_model`.

    `local_path` is a deterministic location (see services/custom_models.py) that is written into the
    compiled config; the files are put there before training and again before a trained model is
    loaded, so the path a run was trained against is always the one it is served from.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    kind: str
    source_kind: str
    source_ref: str | None = None
    revision: str | None = None
    local_path: str
    spec: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Artifact:
    """One exportable, converted-model file a backend can produce from a trained run."""

    id: str
    # File name written inside the export directory, and the S3 object name under the run prefix.
    filename: str


# Shared filename convention for the artifact ids every backend is expected to know how to name
# consistently (a backend need not produce all, or only, these — see its own `artifacts` dict).
# `ExportFormat.assemble` (export/bundle.py) lays out a bundle by artifact filename alone and never
# needs to know which backend produced the model inside it, so the convention lives here rather
# than duplicated per backend.
# `hf_model` is the one artifact that is a whole folder (a Hugging Face model, tokenizer and all), stored as an
# uncompressed zip of it: a language model has no single fixed-shape graph to write.
ARTIFACT_FILENAMES: dict[str, str] = {"onnx": "model.onnx", "hf_model": "model.zip"}


OutputKind = Literal["classification", "regression", "text", "tokens", "detections", "cluster", "anomaly"]


@dataclass
class OutputSpec:
    name: str
    kind: OutputKind
    # Class names in the model's own index order. None for non-classification outputs.
    labels: list[str] | None = None


class LoadedModel(ABC):
    """A trained model resident in memory: the seam `services/model_cache.py`, `services/inference.py`,
    `jobs/export.py` and `domain/evaluate.py` use instead of talking to a specific framework."""

    input_columns: list[str]
    output: OutputSpec

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Raw framework prediction columns (`{feature}_predictions`, `{feature}_probabilities`, ...),
        one row per input row. Consumed directly for batch CSV results, and via `to_output`/
        `golden_prediction` for the single-request/export-verification shapes."""

    @abstractmethod
    def to_output(
        self, predictions: pd.DataFrame, *, top_k: int = 100, input_tokens: list[str] | None = None
    ) -> InferenceOutput:
        """Row 0 of `predictions` as the tagged-union inference response shape
        (`InferenceResponseSchema.output`: classification/regression/text/tokens)."""

    @abstractmethod
    def golden_prediction(self, predictions: pd.DataFrame, threshold: float = 0.0) -> dict[str, float]:
        """Row 0 of `predictions` as a flat `{class_or_feature: value}` dict, `>= threshold`, sorted
        descending. This is the shape `expected.json` embeds in every export bundle; every generated
        devkit/app client parses it, so its shape is part of the export contract and must not change."""

    def close(self) -> None:  # noqa: B027
        """Release native/GPU resources held by this model. Default: nothing to release."""


@dataclass
class EvalResult:
    report: dict[str, Any]
    # Full per-row predictions, for the accompanying predictions.parquet download.
    predictions: pd.DataFrame


@dataclass
class TrainContext:
    """What `jobs/train.py` hands a backend's `train()`.

    Wraps the event-writer and abort machinery so a backend module never has to import
    `omnitrain.events` or `omnitrain.jobs.abort` itself. `heartbeat`/`check_abort` are safe to call
    from the training thread (as a training-framework callback does); `report` is too.
    """

    run_id: str
    config: dict[str, Any]
    # s3fs paths (see services/storage.s3fs_path), readable/writable by pandas/the framework directly.
    dataset_uri: str
    output_uri: str
    workdir: str
    _heartbeat: Callable[[], None]
    _check_abort: Callable[[], None]
    _report: Callable[[int, str, dict[str, float]], None]

    def heartbeat(self) -> None:
        self._heartbeat()

    def check_abort(self) -> None:
        """Raises `omnitrain.jobs.abort.TrainingAborted` if the run has been asked to cancel."""
        self._check_abort()

    def report(self, epoch: int, split: str, metrics: dict[str, float]) -> None:
        self._report(epoch, split, metrics)


class TrainerBackend(ABC):
    id: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str] = ""
    Hyperparameters: ClassVar[type[HyperparamsBase]] = HyperparamsBase
    # Exportable artifacts this backend can convert a trained model into, keyed by Artifact.id.
    artifacts: ClassVar[dict[str, Artifact]] = {}
    # Suffix of an S3 object under the run's results prefix that `preprocessing_manifest` needs
    # beyond the compiled config, if any (e.g. a file of class names the model wrote beside itself).
    metadata_filename: ClassVar[str | None] = None
    # Whether a run on a bring-your-own model may train on a remote worker. A worker keeps the model's files at its
    # own path, so this is only sound for a backend whose TRAINED model does not point back at them: the saved result
    # must load, serve and export from the run's results alone. A framework whose checkpoint re-reads the model from
    # the path in its config fails that, and keeps its custom-model runs on the server.
    remote_custom_models: ClassVar[bool] = False
    # Task ids this backend is the first choice for: it comes first in the create-run list and is what a run
    # uses when the caller names no backend. Every other backend keeps its place after it, in id order.
    default_for: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _registry.register(cls)

    @classmethod
    def available(cls) -> str | None:
        """None if this backend is ready to use; otherwise a user-facing reason it is not (e.g. a
        missing optional dependency). The default assumes any import succeeded, i.e. always available."""
        return None

    @classmethod
    @abstractmethod
    def supports(cls, task: TaskDescriptor) -> bool:
        """Whether this backend can train the given task at all."""

    @classmethod
    @abstractmethod
    def models(cls, task: TaskDescriptor) -> list[ModelChoice]:
        """Selectable models/architectures for this task. Empty is valid (a backend with one
        fixed model per task, e.g. a classical ML backend with no pretrained-weights choice)."""

    @classmethod
    def hyperparameter_specs(cls, task: TaskDescriptor) -> list[ParamSpec]:
        """`ParamSpec`s for this backend's hyperparameters, for the create-run/create-sweep form.

        Default: introspect `Hyperparameters` (see `omnitrain.domain.params.param_specs`), leniently — a
        field with no generic representation (a mixed type like `int | Literal["auto"]`) is
        skipped rather than raising, and `modelId` is always skipped since it's exposed via
        `models(task)` instead. Override this when defaults or bounds vary by task (epoch and
        batch-size defaults that differ between a classifier and a language model, say) or when a field deserves a
        richer spec than generic introspection can produce.
        """
        return [p for p in param_specs(cls.Hyperparameters, strict=False) if p.name != "modelId"]

    @classmethod
    def custom_model_kinds(cls, task: TaskDescriptor) -> list[CustomModelKind]:
        """The bring-your-own model kinds this backend can train for `task`. Default: none."""
        return []

    @classmethod
    def suggest_custom_kind(cls, config: dict[str, Any]) -> str | None:
        """Which of this backend's `custom_model_kinds` a Hugging Face `config.json` says the model is
        (judged from its `architectures`), or None when the config does not say. Default: None."""
        return None

    @classmethod
    def validate_custom_model(cls, task: TaskDescriptor, ref: CustomModelRef) -> None:
        """Check that the files at `ref.local_path` really are a usable model of `ref.kind` for `task`
        (runs in the validation job, after the generic file checks). Raise `ConfigError` with a
        user-facing message if not. Default: accept."""
        return None

    @classmethod
    @abstractmethod
    def compile(
        cls, task: TaskDescriptor, ctx: SnapshotContext, hp: HyperparamsBase, custom: CustomModelRef | None = None
    ) -> dict[str, Any]:
        """Turn a task descriptor, snapshot context and validated hyperparameters into this
        backend's own training config (opaque outside the backend; stored verbatim as
        `training_runs.config`). Raises `ConfigError` for a user-correctable problem.

        `custom` is passed (and only then) when the run trains on a bring-your-own model instead of a
        built-in; `hp.model_id` is then that model's "custom:{uuid}" id, which the backend must not try
        to look up in its own catalog."""

    @classmethod
    @abstractmethod
    def train(cls, run: TrainContext) -> LoadedModel:
        """Train synchronously (runs in a worker thread/executor). Must call `run.check_abort()` at
        any point it is safe to stop, and should call `run.report(...)` with progress. Writes the
        trained model under `run.output_uri` and returns it already loaded (so the caller can
        evaluate it immediately, without a reload from storage). Raise on failure; raise
        `abort.TrainingAborted` (via `run.check_abort()`) to stop early."""

    @classmethod
    @abstractmethod
    def load(cls, model_dir: str) -> LoadedModel:
        """Load a trained model from a local directory (already downloaded from `run.output_uri`)."""

    @classmethod
    def evaluate(
        cls, model: LoadedModel, df: pd.DataFrame, split_column: str, item_id_column: str
    ) -> EvalResult | None:
        """Build the evaluation report + predictions download for a trained model against `df`
        (typically the test split, see `domain/evaluate.pick_eval_split`). Returns None if there
        is nothing to evaluate. Default: no evaluation report support."""
        return None

    @classmethod
    @abstractmethod
    def convert(cls, model: LoadedModel, artifact_id: str, workdir: str) -> str:
        """Write `cls.artifacts[artifact_id]` to a file under `workdir` and return its path."""

    @classmethod
    def preprocessing_manifest(cls, run_id: str, config: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, Any]:
        """The `preprocessing.json` a bare model export needs to be usable: exact preprocessing
        parameters (image resize/normalize, tokenizer params, ...) and, for classification outputs,
        the class list in the model's own index order. `meta` is the parsed contents of the S3
        object named by `metadata_filename`, or None if `metadata_filename` is unset or the object
        was not found. The default (no metadata file, nothing to add beyond the compiled config)
        raises NotImplementedError; the export README then tells the user so."""
        raise NotImplementedError


__all__ = [
    "ARTIFACT_FILENAMES",
    "MAX_SEED",
    "LR_SCHEDULES",
    "grad_clip_spec",
    "lr_schedule_spec",
    "mixed_precision_spec",
    "refuse_unsupported",
    "seed_spec",
    "warmup_spec",
    "weight_decay_spec",
    "Artifact",
    "ConfigError",
    "CustomModelKind",
    "CustomModelRef",
    "EvalResult",
    "HyperparamsBase",
    "LoadedModel",
    "ModelChoice",
    "OutputKind",
    "OutputSpec",
    "TrainContext",
    "TrainerBackend",
]
