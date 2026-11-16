"""E2a (RQ2): is an augmented snapshot reproducible?

The platform seeds every augmented copy from (augmentation config, pool item, copy index)
(`augmentation.pipeline.seed_for`, with `config_fingerprint`). The snapshot id is deliberately not part of the seed,
so a SECOND snapshot built from the same draft with the same config gets the same copies. For every shipped
augmentation op of the image, text, audio and tabular modalities, apply it to synthetic originals:

  * twice with the platform's seed: are the two outputs byte-identical? (the claim)
  * twice with a fresh OS-entropy generator: are they identical? (the baseline a naive implementation gives)
  * with the next copy index: does it differ? (the copies are not duplicates of each other)
  * as two snapshots of the same draft and config: identical under the platform's seed, and under the scheme the
    platform used before (snapshot id, item, copy), reproduced here as `old_seed`, for comparison.

The whole thing is then repeated in a second Python process with a different PYTHONHASHSEED, and the digests are
compared across processes, because a rebuild happens in another process and Python randomises `hash()` per process.
Video ops are left out: they need whole clips decoded and add nothing to the question.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
from typing import Any

import numpy as np

from _common import save

from omnitrain.plugins.augmentation import media
from omnitrain.plugins.augmentation.config import AugmentationConfig, AugmentationOpConfig
from omnitrain.plugins.augmentation.pipeline import config_fingerprint, seed_for
from omnitrain.plugins.augmentation.registry import list_augmentations

VERSION = "00000000-0000-7000-8000-00000000e2a0"
SECOND_VERSION = "00000000-0000-7000-8000-00000000e2a1"  # another snapshot of the same draft, same config
ORIGINALS = 12
COPIES = 3
WORDS = "the quick brown fox jumps over a lazy dog while seven wizards quietly judge big vexing problems".split()


def originals(modality: str) -> list[Any]:
    rng = np.random.default_rng(2026)
    if modality == "vision":
        from PIL import Image

        return [Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "RGB") for _ in range(ORIGINALS)]
    if modality == "audio":
        t = np.arange(8000, dtype=np.float32) / 8000
        return [
            media.AudioClip(
                (0.5 * np.sin(2 * np.pi * (220 + 40 * i) * t) + 0.05 * rng.standard_normal(8000)).astype(np.float32)[None, :],
                8000,
            )
            for i in range(ORIGINALS)
        ]
    if modality == "text":
        return [" ".join(rng.choice(WORDS, size=int(rng.integers(8, 18)))) for _ in range(ORIGINALS)]
    if modality == "tabular":
        return [
            {**{f"f{j}": float(rng.normal(j, 1 + j)) for j in range(5)}, "kind": str(rng.choice(["a", "b"]))}
            for _ in range(ORIGINALS)
        ]
    raise ValueError(modality)


def digest(modality: str, sample: Any) -> str:
    """A canonical byte form of a sample, hashed. Images go through the platform's own encoder (PNG, lossless)."""
    if modality == "vision":
        data = media.encode_image(sample, ".png").data
    elif modality == "audio":
        data = np.ascontiguousarray(sample.samples, dtype=np.float32).tobytes() + str(sample.sample_rate).encode()
    elif modality == "text":
        data = sample.encode("utf-8")
    else:
        data = json.dumps(sample, sort_keys=True, default=float).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def old_seed(version_id: str, item_id: str, copy_index: int) -> int:
    """The seed the platform used up to commit 19baeb4: it included the snapshot id, so two snapshots differed."""
    raw = hashlib.sha256(f"{version_id}:{item_id}:{copy_index}".encode()).digest()
    return int.from_bytes(raw[:8], "big")


def measure() -> dict[str, Any]:
    out: dict[str, Any] = {"ops": [], "digests": {}}
    for modality in ("vision", "text", "audio", "tabular"):
        samples = originals(modality)
        ops = [op for op in list_augmentations() if op.modality == modality]
        for op in ops:
            params = op.Params()
            # Dataset-level state comes from the originals for inline modalities only (see Augmentation.prepare).
            state = op.prepare(samples if modality in ("text", "tabular") else [])
            config_key = config_fingerprint(
                AugmentationConfig(copies_per_item=COPIES, ops=[AugmentationOpConfig(id=op.id)])
            )
            same_seed = unseeded = differs_by_copy = total = across_new = across_old = 0
            for i, sample in enumerate(samples):
                per_copy = []
                for k in range(COPIES):
                    # The snapshot id is not an input of the platform's seed: both snapshots derive this one.
                    seed = seed_for(config_key, f"item-{i}", k)
                    a = digest(modality, op.apply(sample, params, random.Random(seed), state))
                    b = digest(modality, op.apply(sample, params, random.Random(seed), state))
                    across_new += a == digest(
                        modality, op.apply(sample, params, random.Random(seed_for(config_key, f"item-{i}", k)), state)
                    )
                    old_a = digest(modality, op.apply(sample, params, random.Random(old_seed(VERSION, f"item-{i}", k)), state))
                    old_b = digest(
                        modality, op.apply(sample, params, random.Random(old_seed(SECOND_VERSION, f"item-{i}", k)), state)
                    )
                    across_old += old_a == old_b
                    c = digest(modality, op.apply(sample, params, random.Random(), state))
                    d = digest(modality, op.apply(sample, params, random.Random(), state))
                    total += 1
                    same_seed += a == b
                    unseeded += c == d
                    per_copy.append(a)
                    out["digests"][f"{op.id}/{i}/{k}"] = a
                differs_by_copy += len(set(per_copy)) > 1
            out["ops"].append(
                {
                    "op": op.id,
                    "modality": modality,
                    "trials": total,
                    "identicalWithPlatformSeed": same_seed,
                    "identicalWithoutSeed": unseeded,
                    "itemsWhoseCopiesDiffer": differs_by_copy,
                    "identicalAcrossSnapshots": across_new,
                    "identicalAcrossSnapshotsOldScheme": across_old,
                    "items": len(samples),
                }
            )
    return out


def main() -> None:
    if "--child" in sys.argv:
        print(json.dumps(measure()["digests"]))
        return
    here = measure()
    # A second process with another hash seed, as a real rebuild would be.
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    child = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True, env=env, check=True)
    other = json.loads(child.stdout.strip().splitlines()[-1])
    keys = sorted(here["digests"])
    cross = sum(here["digests"][k] == other.get(k) for k in keys)
    ops = here["ops"]
    trials = sum(o["trials"] for o in ops)
    save(
        "e2a_reproducibility",
        {
            "ops": ops,
            "opCount": len(ops),
            "trials": trials,
            "identicalWithPlatformSeed": sum(o["identicalWithPlatformSeed"] for o in ops),
            "identicalWithoutSeed": sum(o["identicalWithoutSeed"] for o in ops),
            "identicalAcrossSnapshots": sum(o["identicalAcrossSnapshots"] for o in ops),
            "identicalAcrossSnapshotsOldScheme": sum(o["identicalAcrossSnapshotsOldScheme"] for o in ops),
            "crossProcessCompared": len(keys),
            "crossProcessIdentical": cross,
            "originalsPerModality": ORIGINALS,
            "copiesPerOriginal": COPIES,
        },
    )
    for o in ops:
        print(f"  {o['op']:28s} seeded {o['identicalWithPlatformSeed']}/{o['trials']}  unseeded {o['identicalWithoutSeed']}/{o['trials']}  copies differ {o['itemsWhoseCopiesDiffer']}/{o['items']}")
    print(f"  cross-process identical: {cross}/{len(keys)}")
    print(
        "  two snapshots, same config: "
        f"{sum(o['identicalAcrossSnapshots'] for o in ops)}/{trials} now, "
        f"{sum(o['identicalAcrossSnapshotsOldScheme'] for o in ops)}/{trials} with the old seed"
    )


if __name__ == "__main__":
    main()
