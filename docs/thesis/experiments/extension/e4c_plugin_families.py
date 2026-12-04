"""E4c: the other six plugin families. Does a new plugin reach every place a user meets it, with no platform file edited?

E4b defines one new task, headline score and sweep strategy at run time. This script does the same for the six
families E4b leaves out: trainer backend, export format, dataset export format, preprocessing op, augmentation op and
model source. Each throwaway plugin is a class defined here (so no file of the platform is edited) and is removed from
its registry afterwards. For each one the script asks the platform's own functions, the ones the HTTP routes call,
what a user would see:

  * backend            listed for a task (`trainable_backends`, what the create-run page offers), its settings form
                       (`describe(...).params`, generated from the plugin's `Hyperparameters`), its model list, an
                       out-of-range value refused by the same validation the run route uses, a run config compiled
  * export format      offered for a run of a backend that makes its artifact (`list_export_formats(task, backend)`),
                       not offered for one that does not
  * dataset export     offered for a snapshot of a task it supports (`list_dataset_export_formats`)
  * preprocessing op   listed for a task (`list_preprocessing`), its form (`param_specs`), a snapshot config that names
                       it accepted and one with a bad parameter refused (`validate_config`), and the op applied
  * augmentation op    the same, through the augmentation registry
  * model source       listed (`list_sources`, which the API and the worker queue read) and its reference check called;
                       the web import form names its two sources itself, so a new source still needs a web edit

It also switches each plugin off the way an administrator does (`plugin_settings`), and checks that it then
disappears from the listing. What it does NOT do: train with the throwaway backend or assemble a bundle with the
throwaway format. Those need real code (E4 counts what real backends cost); this asks only what the platform needs
from a plugin author before the plugin shows up and is checked.

    server/.venv/Scripts/python.exe docs/thesis/experiments/extension/e4c_plugin_families.py
"""

import inspect
import pathlib
import random
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import save  # noqa: E402

from pydantic import Field  # noqa: E402


def source_lines(cls: type) -> int:
    """Non-blank lines of the class body as written, which is what a plugin author types."""
    return len([ln for ln in textwrap.dedent(inspect.getsource(cls)).splitlines() if ln.strip()])


@contextmanager
def switched_off(kind: str, plugin_id: str) -> Iterator[None]:
    """An administrator's 'off' for this plugin (all tasks), undone afterwards."""
    from omnitrain.services import plugin_settings

    key = (kind, plugin_id, plugin_settings._ALL_TASKS)
    plugin_settings._state[key] = False
    try:
        yield
    finally:
        plugin_settings._state.pop(key, None)


def task(task_id: str):
    from omnitrain.domain.task_registry import get_task_descriptor

    return get_task_descriptor(task_id)


def backend_plugin() -> dict[str, Any]:
    from omnitrain.api.routers import training as _routes  # noqa: F401  (the route module imports cleanly)
    from omnitrain.domain.task_registry import SnapshotContext
    from omnitrain.plugins.backends.base import HyperparamsBase, ModelChoice, TrainerBackend, _registry
    from omnitrain.plugins.backends.registry import describe, list_backends, trainable_backends
    from omnitrain.services.training import _check_builtin_model

    before = len(list_backends())

    class ThrowawayNeighboursBackend(TrainerBackend):
        id = "throwaway_knn"
        label = "Nearest neighbours"
        description = "k-nearest neighbours for tables."

        class Hyperparameters(HyperparamsBase):
            neighbours: int = Field(5, ge=1, le=50, description="How many neighbours vote.")

        @classmethod
        def supports(cls, task):
            return task.id == "tabular_classification"

        @classmethod
        def models(cls, task):
            return [ModelChoice(id="knn", label="k-nearest neighbours")]

        @classmethod
        def compile(cls, task, ctx, hp, custom=None):
            return {"model": hp.model_id or "knn", "neighbours": hp.neighbours, "classes": ctx.label_class_names}

        @classmethod
        def train(cls, run):
            raise NotImplementedError

        @classmethod
        def load(cls, model_dir):
            raise NotImplementedError

        @classmethod
        def convert(cls, model, artifact_id, workdir):
            raise NotImplementedError

    t = task("tabular_classification")
    try:
        offered = [b.id for b in trainable_backends(t)]
        info = describe(ThrowawayNeighboursBackend, t)
        form = {p.name: p for p in info.params}
        good = ThrowawayNeighboursBackend.Hyperparameters.model_validate({"modelId": "knn", "neighbours": 7})
        try:
            ThrowawayNeighboursBackend.Hyperparameters.model_validate({"neighbours": 500})
            refused = False
        except ValueError:
            refused = True
        config = ThrowawayNeighboursBackend.compile(t, SnapshotContext(label_class_names=["a", "b"]), good)
        with switched_off("backend", ThrowawayNeighboursBackend.id):
            hidden = ThrowawayNeighboursBackend.id not in [b.id for b in trainable_backends(t)]
        return {
            "family": "backend",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayNeighboursBackend),
            "filesEdited": 0,
            "listedForTask": ThrowawayNeighboursBackend.id in offered,
            "notListedForOtherTask": ThrowawayNeighboursBackend.id not in [b.id for b in trainable_backends(task("image_classification"))],
            "formHasOwnSetting": "neighbours" in form and form["neighbours"].max == 50,
            "modelsListed": [m.id for m in info.models] == ["knn"],
            "builtinModelAccepted": _check_builtin_model(ThrowawayNeighboursBackend, "tabular_classification", good) is None,
            "outOfRangeRefused": refused,
            "configCompiled": config == {"model": "knn", "neighbours": 7, "classes": ["a", "b"]},
            "hiddenWhenSwitchedOff": hidden,
            "formFields": sorted(form),
        }
    finally:
        _registry.unregister(ThrowawayNeighboursBackend.id)


def export_plugin() -> dict[str, Any]:
    from omnitrain.plugins.backends.registry import get_backend
    from omnitrain.plugins.export.formats.base import ExportFormat, _registry
    from omnitrain.plugins.export.registry import list_export_formats

    before = len(_registry.all())

    class ThrowawayOnnxOnly(ExportFormat):
        id = "throwaway_onnx_only"
        label = "ONNX model only"
        description = "The bare model file, nothing else."
        artifact = "onnx"

        @classmethod
        def assemble(cls, ctx):
            ctx.place_model()

    t = task("tabular_classification")
    try:
        for_sklearn = [f.id for f in list_export_formats(t, get_backend("sklearn"))]
        for_llm = [f.id for f in list_export_formats(task("text_generation"), get_backend("llm"))]
        with switched_off("export_format", ThrowawayOnnxOnly.id):
            hidden = ThrowawayOnnxOnly.id not in [f.id for f in list_export_formats(t, get_backend("sklearn"))]
        return {
            "family": "export format",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayOnnxOnly),
            "filesEdited": 0,
            "offeredWhereArtifactExists": ThrowawayOnnxOnly.id in for_sklearn,
            "notOfferedWithoutArtifact": ThrowawayOnnxOnly.id not in for_llm,
            "hiddenWhenSwitchedOff": hidden,
        }
    finally:
        _registry.unregister(ThrowawayOnnxOnly.id)


def dataset_export_plugin() -> dict[str, Any]:
    from omnitrain.plugins.dataset_export.base import DatasetExportFormat, _registry
    from omnitrain.plugins.dataset_export.registry import list_dataset_export_formats

    before = len(_registry.all())

    class ThrowawayLabelsOnly(DatasetExportFormat):
        id = "throwaway_labels_only"
        label = "Labels only"
        description = "One CSV of item ids and labels per split."

        @classmethod
        def supports(cls, task):
            return task.modality == "tabular"

        @classmethod
        def build(cls, ctx):
            return iter(())

    try:
        tabular = [f.id for f in list_dataset_export_formats(task("tabular_classification"))]
        image = [f.id for f in list_dataset_export_formats(task("image_classification"))]
        with switched_off("dataset_export_format", ThrowawayLabelsOnly.id):
            hidden = ThrowawayLabelsOnly.id not in [f.id for f in list_dataset_export_formats(task("tabular_classification"))]
        return {
            "family": "dataset export format",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayLabelsOnly),
            "filesEdited": 0,
            "offeredForSupportedTask": ThrowawayLabelsOnly.id in tabular,
            "notOfferedForOtherTask": ThrowawayLabelsOnly.id not in image,
            "hiddenWhenSwitchedOff": hidden,
        }
    finally:
        _registry.unregister(ThrowawayLabelsOnly.id)


def op_plugin(kind: str) -> dict[str, Any]:
    """A text op that lower-cases every field (preprocessing) or upper-cases one at random (augmentation)."""
    from omnitrain.plugins.augmentation.base import ParamsModel

    if kind == "preprocessing":
        from omnitrain.plugins.preprocessing.base import Preprocessing as Base
        from omnitrain.plugins.preprocessing.base import _registry
        from omnitrain.plugins.preprocessing.config import PreprocessingConfig as Config
        from omnitrain.plugins.preprocessing.registry import PreprocessingConfigError as ConfigError
        from omnitrain.plugins.preprocessing.registry import list_preprocessing as listing
        from omnitrain.plugins.preprocessing.registry import param_specs, validate_config

        class ThrowawayTrimText(Base):
            id = "throwaway_trim_text"
            label = "Trim to a length"
            modality: ClassVar[str] = "text"

            class Params(ParamsModel):
                max_chars: int = Field(200, ge=1, le=10_000, description="Characters to keep.")

            @classmethod
            def apply(cls, sample, params, state=None):
                return sample[: params.max_chars]

        plugin = ThrowawayTrimText
        applied = plugin.apply("abcdef", plugin.Params(max_chars=3)) == "abc"
        config = {"ops": [{"id": plugin.id, "params": {"maxChars": 3}}]}
        bad = {"ops": [{"id": plugin.id, "params": {"maxChars": 0}}]}
    else:
        from omnitrain.plugins.augmentation.base import Augmentation as Base
        from omnitrain.plugins.augmentation.base import _registry
        from omnitrain.plugins.augmentation.config import AugmentationConfig as Config
        from omnitrain.plugins.augmentation.registry import AugmentationConfigError as ConfigError
        from omnitrain.plugins.augmentation.registry import list_augmentations as listing
        from omnitrain.plugins.augmentation.registry import param_specs, validate_config

        class ThrowawayShoutText(Base):
            id = "throwaway_shout_text"
            label = "Shout sometimes"
            modality: ClassVar[str] = "text"

            class Params(ParamsModel):
                probability: float = Field(0.5, ge=0, le=1, description="Chance of upper-casing a text.")

            @classmethod
            def apply(cls, sample, params, rng, state=None):
                return sample.upper() if rng.random() < params.probability else sample

        plugin = ThrowawayShoutText
        applied = plugin.apply("hi", plugin.Params(probability=1.0), random.Random(0)) == "HI"
        config = {"copies": 1, "ops": [{"id": plugin.id, "params": {"probability": 1.0}}]}
        bad = {"copies": 1, "ops": [{"id": plugin.id, "params": {"probability": 2.0}}]}

    t = task("text_classification")
    before = len(_registry.all()) - 1
    try:
        listed = plugin.id in [op.id for op in listing(t)]
        form = {p.name: p for p in param_specs(plugin)}
        try:
            validate_config(t, Config.model_validate(config))
            accepted = True
        except ConfigError:
            accepted = False
        try:
            validate_config(t, Config.model_validate(bad))
            refused = False
        except ConfigError:
            refused = True
        with switched_off(kind, plugin.id):
            hidden = plugin.id not in [op.id for op in listing(t)]
        return {
            "family": f"{kind} op",
            "builtIn": before,
            "pluginLines": source_lines(plugin),
            "filesEdited": 0,
            "listedForTask": listed,
            "notListedForOtherModality": plugin.id not in [op.id for op in listing(task("image_classification"))],
            "formHasOwnSetting": len(form) == 1,
            "configAccepted": accepted,
            "badParameterRefused": refused,
            "applied": applied,
            "hiddenWhenSwitchedOff": hidden,
        }
    finally:
        _registry.unregister(plugin.id)


def source_plugin() -> dict[str, Any]:
    from omnitrain.plugins.model_sources import SourceRefError, list_sources
    from omnitrain.plugins.model_sources.base import ModelSource, _registry

    before = len(list_sources())

    class ThrowawayCompanyMirror(ModelSource):
        id = "throwaway_mirror"
        label = "Company model mirror"
        needs_ref = True

        @classmethod
        def normalize_ref(cls, ref):
            ref = (ref or "").strip()
            if not ref.startswith("mirror://"):
                raise SourceRefError("A mirror reference starts with mirror://")
            return ref

    try:
        listed = ThrowawayCompanyMirror.id in [s.id for s in list_sources()]
        ok = ThrowawayCompanyMirror.normalize_ref(" mirror://vit ") == "mirror://vit"
        try:
            ThrowawayCompanyMirror.normalize_ref("https://elsewhere")
            refused = False
        except SourceRefError:
            refused = True
        return {
            "family": "model source",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayCompanyMirror),
            "filesEdited": 0,
            "listedByRegistry": listed,
            "referenceAccepted": ok,
            "badReferenceRefused": refused,
        }
    finally:
        _registry.unregister(ThrowawayCompanyMirror.id)


def main() -> None:
    rows = [
        backend_plugin(),
        export_plugin(),
        dataset_export_plugin(),
        op_plugin("preprocessing"),
        op_plugin("augmentation"),
        source_plugin(),
    ]
    for r in rows:
        flags = {k: v for k, v in r.items() if isinstance(v, bool)}
        print(f"  {r['family']:22s} built-in={r['builtIn']:3d} lines={r['pluginLines']:3d} "
              f"checks={sum(flags.values())}/{len(flags)}  " + " ".join(k for k, v in flags.items() if not v))
    save("e4c_plugin_families", {"rows": rows})


if __name__ == "__main__":
    main()
