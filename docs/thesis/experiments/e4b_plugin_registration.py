"""E4b (RQ1, principle 4): what does it take to add one more task, headline score or sweep strategy today?

E4 counted what three past extensions cost in the repository's history. This one asks the question of the code as
it is now, for the three families that became plugins most recently. For each family it defines ONE new plugin at
run time, inside this script (so no file of the platform is edited), and then checks that the platform's own
entry points see it:

  * task            `TASK_REGISTRY`, `registry_json()` (what `schema/task_registry.json` is written from), and
                    whether the task can be looked up by the id a project would store (`projects.task` is text)
  * headline score  `primary_score` on an evaluation whose report carries only the new metric
  * sweep strategy  `list_strategies()` (what `GET /api/sweep-strategies` returns) and `expand_sweep`

It reports the number of source lines the plugin needed and what each entry point returned. Throwaway plugins are
removed from their registries afterwards, so a rerun starts clean.
"""

import inspect
import random
import textwrap
from types import SimpleNamespace
from typing import Any

from _common import save


def source_lines(cls: type) -> int:
    """Non-blank lines of the class body as written, which is what a plugin author types."""
    return len([ln for ln in textwrap.dedent(inspect.getsource(cls)).splitlines() if ln.strip()])


def task_plugin() -> dict[str, Any]:
    from omnitrain.domain.task_registry import TASK_REGISTRY, find_task_descriptor, registry_json
    from omnitrain.tasks.base import TASKS, ItemSpec
    from omnitrain.tasks.builtin._common import IMAGE_MIME, IMAGE_PATH, ClassificationTask, col

    before = len(TASK_REGISTRY)

    class ThrowawayLeafClassification(ClassificationTask):
        id = "throwaway_leaf_classification"
        label = "Leaf Classification"
        modality = "vision"
        item_spec = ItemSpec(payload="file", accept=IMAGE_MIME)
        source_column = col(IMAGE_PATH, "storage_uri")

    try:
        entry = registry_json()["tasks"].get(ThrowawayLeafClassification.id)
        return {
            "family": "task",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayLeafClassification),
            "filesEdited": 0,
            "registryGrew": len(TASK_REGISTRY) == before + 1,
            "lookupByStoredId": find_task_descriptor(ThrowawayLeafClassification.id) is not None,
            "inSchemaJson": entry is not None,
            "inferenceContractDerived": bool(entry and "inferenceInputSpec" in entry),
            "snapshotColumns": [c["name"] for c in entry["columns"]] if entry else [],
        }
    finally:
        TASKS.unregister(ThrowawayLeafClassification.id)


def score_plugin() -> dict[str, Any]:
    from omnitrain.scoring import list_scores
    from omnitrain.scoring.base import _registry
    from omnitrain.scoring.base import HeadlineScore
    from omnitrain.services.evaluation_score import primary_score

    before = len(list_scores())

    class ThrowawayBalancedAccuracy(HeadlineScore):
        id = "throwaway_balanced_accuracy"
        label = "Balanced accuracy"
        order = 5

    evaluation = SimpleNamespace(report={"overall": {"throwaway_balanced_accuracy": 0.81, "accuracy": 0.9}}, accuracy=None)
    try:
        score = primary_score(evaluation)  # type: ignore[arg-type]
        return {
            "family": "headline score",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayBalancedAccuracy),
            "filesEdited": 0,
            "listGrew": len(list_scores()) == before + 1,
            "chosenAsHeadline": bool(score and score.metric == ThrowawayBalancedAccuracy.id),
            "labelCarriedToClient": bool(score and score.label == "Balanced accuracy"),
            "directionCarriedToClient": bool(score and score.higher_is_better),
        }
    finally:
        _registry.unregister(ThrowawayBalancedAccuracy.id)


def strategy_plugin() -> dict[str, Any]:
    from omnitrain.services.sweep import expand_sweep
    from omnitrain.sweep_strategies import list_strategies
    from omnitrain.sweep_strategies.base import SweepStrategy, _registry

    before = len(list_strategies())

    class ThrowawayLastValueOnly(SweepStrategy):
        id = "throwaway_last_value_only"
        label = "Last value of each setting"
        description = "One trial that takes the last candidate of every hyperparameter."

        @classmethod
        def trials(cls, search_space, max_trials, rng):
            return [{name: values[-1] for name, values in search_space.items()}]

    space = {"epochs": [5, 10, 20], "learningRate": [0.01, 0.001]}
    try:
        trials = expand_sweep(space, ThrowawayLastValueOnly.id, 10, random.Random(0))
        listed = [s.id for s in list_strategies()]
        return {
            "family": "sweep strategy",
            "builtIn": before,
            "pluginLines": source_lines(ThrowawayLastValueOnly),
            "filesEdited": 0,
            "listGrew": len(listed) == before + 1,
            "listedByEndpointFunction": ThrowawayLastValueOnly.id in listed,
            "expandedTrials": trials,
            "expandedAsDefined": trials == [{"epochs": 20, "learningRate": 0.001}],
        }
    finally:
        _registry.unregister(ThrowawayLastValueOnly.id)


def layering() -> dict[str, Any]:
    """Run the platform's own import-layering rules (tests/test_layering.py) and count what they cover."""
    import importlib.util

    from _common import ROOT

    spec = importlib.util.spec_from_file_location("test_layering", ROOT / "server" / "tests" / "test_layering.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    found = mod._imports()
    violations = [
        (layer, target)
        for layer, allowed in mod.ALLOW.items()
        for target in found[layer]
        if target not in allowed
    ] + [(layer, target) for layer, denied in mod.DENY.items() for target in found[layer] if target in denied]
    return {
        "strictLayers": len(mod.ALLOW),
        "looseLayers": len(mod.DENY),
        "importSites": sum(len(where) for targets in found.values() for where in targets.values()),
        "layerTargetPairs": sum(len(targets) for targets in found.values()),
        "violations": len(violations),
    }


def main() -> None:
    rows = [task_plugin(), score_plugin(), strategy_plugin()]
    for r in rows:
        print(f"  {r['family']:15s} built-in={r['builtIn']:3d} plugin lines={r['pluginLines']:2d}  " + "  ".join(f"{k}={v}" for k, v in r.items() if isinstance(v, bool)))
    lay = layering()
    print(f"  layering: {lay}")
    save("e4b_plugin_registration", {"rows": rows, "layering": lay})


if __name__ == "__main__":
    main()
