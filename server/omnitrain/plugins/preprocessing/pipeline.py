"""Resolve a configured set of preprocessing ops over samples. No rng: same input, same output."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from omnitrain.plugins.preprocessing.base import ParamsModel, Preprocessing, _registry
from omnitrain.plugins.preprocessing.config import PreprocessingConfig, SplitName
from omnitrain.plugins.preprocessing.registry import get_preprocessing

# The name of the stored form of a snapshot's ops, which serving and every generated client read. A client refuses
# a name (or an op) it does not know, so change the name if an op's meaning changes.
REPLAY_RECIPE = "dataset_ops_v1"


@dataclass
class ConfiguredOp:
    op: type[Preprocessing]
    params: ParamsModel
    splits: set[SplitName]
    state: Any = None

    def record(self) -> dict[str, Any]:
        """What was applied, stored on the preprocessed item so the UI can show it."""
        return {"id": self.op.id, "params": self.params.model_dump(by_alias=True)}

    def recipe(self) -> dict[str, Any]:
        """Everything needed to run this op again on a new input, as JSON."""
        return {**self.record(), "state": self.op.state_to_json(self.state)}


def build_plan(config: PreprocessingConfig, train_samples: Sequence[Any]) -> list[ConfiguredOp]:
    """Resolve a validated config into ops with parsed params and their train-fitted state."""
    plan = []
    for op_config in config.ops:
        op = get_preprocessing(op_config.id)
        plan.append(
            ConfiguredOp(
                op=op,
                params=op.Params.model_validate(op_config.params),
                splits=set(op_config.splits),
                state=op.fit(train_samples),
            )
        )
    return plan


def ops_for_split(plan: list[ConfiguredOp], split: SplitName) -> list[ConfiguredOp]:
    """The ops (in configured order) that apply to a given item's split."""
    return [c for c in plan if split in c.splits]


def replay_recipe_of(plan: list[ConfiguredOp]) -> dict[str, Any]:
    """What serving repeats: the TRAIN split's ops, since those made what the model learned from. An op that ran
    only on validation or test changed what the model was scored on, not what it knows."""
    return {"recipe": REPLAY_RECIPE, "ops": [c.recipe() for c in ops_for_split(plan, "train")]}


def replay_ops(recipe: dict[str, Any]) -> list[ConfiguredOp]:
    """The ops of a stored recipe, ready to apply. Refuses a recipe or an op it does not know: skipping one would
    quietly feed the model something it never saw. An op an administrator has switched off still replays."""
    if recipe.get("recipe") != REPLAY_RECIPE:
        raise ValueError(f"Unknown preprocessing recipe {recipe.get('recipe')!r}")
    ops = []
    for entry in recipe["ops"]:
        op = _registry.find(entry["id"])
        if op is None:
            raise ValueError(f"The snapshot used the preprocessing op {entry['id']!r}, which is not installed")
        ops.append(
            ConfiguredOp(
                op=op,
                params=op.Params.model_validate(entry["params"]),
                splits={"train"},
                state=op.state_from_json(entry.get("state")),
            )
        )
    return ops


def preprocess(sample: Any, ops: Sequence[ConfiguredOp]) -> tuple[Any, list[dict[str, Any]]]:
    """Apply every op selected for this item's split, in order."""
    applied = []
    for c in ops:
        sample = c.op.apply(sample, c.params, c.state)
        applied.append(c.record())
    return sample, applied
