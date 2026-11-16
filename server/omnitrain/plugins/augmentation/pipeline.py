"""Run a configured set of augmentation ops over samples, deterministically."""

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from omnitrain.plugins.augmentation.base import Augmentation, ParamsModel
from omnitrain.plugins.augmentation.config import AugmentationConfig
from omnitrain.plugins.augmentation.registry import get_augmentation


@dataclass
class ConfiguredOp:
    op: type[Augmentation]
    params: ParamsModel
    probability: float
    state: Any = None

    def record(self) -> dict[str, Any]:
        """What was applied, stored on the augmented item so the UI can show it."""
        return {"id": self.op.id, "params": self.params.model_dump(by_alias=True)}


def build_plan(config: AugmentationConfig, originals: Sequence[Any]) -> list[ConfiguredOp]:
    """Resolve a validated config into ops with parsed params and their dataset-level state."""
    plan = []
    for op_config in config.ops:
        op = get_augmentation(op_config.id)
        plan.append(
            ConfiguredOp(
                op=op,
                params=op.Params.model_validate(op_config.params),
                probability=op_config.probability,
                state=op.prepare(originals),
            )
        )
    return plan


def config_fingerprint(config: Any) -> str:
    """A stable digest of an augmentation config (ops, params, probabilities, copies), whatever its key order."""
    payload = config.model_dump(mode="json") if hasattr(config, "model_dump") else config
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_for(config_key: object, item_id: object, copy_index: int) -> int:
    """Stable per (augmentation config, pool item, copy).

    The snapshot id is deliberately NOT part of the seed: two snapshots built from the same draft with the same
    augmentation config get the same copies, which is what "the same data and the same settings give the same
    dataset" means to a user. Pass `config_fingerprint(config)` and the POOL ancestor's id (not a preprocessed
    replacement's, whose id is new in every snapshot)."""
    digest = hashlib.sha256(f"{config_key}:{item_id}:{copy_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def augment(sample: Any, plan: Sequence[ConfiguredOp], rng: random.Random) -> tuple[Any, list[dict[str, Any]]]:
    """Apply each op with its probability. If none fires, one is forced so a copy is never a plain duplicate."""
    chosen = [c for c in plan if rng.random() < c.probability]
    if not chosen:
        chosen = [rng.choice(plan)]
    for c in chosen:
        sample = c.op.apply(sample, c.params, rng, c.state)
    return sample, [c.record() for c in chosen]
