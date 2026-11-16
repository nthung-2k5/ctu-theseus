"""E1 (RQ1): how much hand-written configuration does the platform replace?

For every (task, trainer backend) pair the platform can train without a brought model, compile the training
configuration from NOTHING but a snapshot description, i.e. with zero hyperparameters supplied, and measure what the
user would otherwise have had to write by hand: the lines of the YAML file the platform stores (`config.yaml`) and its
leaf settings. Also count how many settings the form offers as optional knobs. No model is trained.

The leaves are then split in two. The platform compiles the same task from two different snapshot descriptions (3
classes and 4 feature columns, then 6 classes and 7 feature columns with other names); a leaf whose value or existence differs between the
two is DERIVED FROM THE DATA (column names, class lists, counts), which anyone writing the file by hand would also have
to copy out of the dataset. The other leaves are DEFAULT DECISIONS the platform made for the user: model, schedule,
optimiser, sizes. Only the second group is configuration the user was spared deciding.

A participant study would answer RQ1 directly; this measures the part that can be measured without one.
"""

from typing import Any

import yaml
from _common import ROOT, save


def ensure_server_on_path() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "server"))


def flat(node: Any, path: tuple[Any, ...] = ()) -> dict[tuple[Any, ...], Any]:
    """Every leaf of a nested config as {path: value}; list elements are leaves with their index in the path."""
    out: dict[tuple[Any, ...], Any] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            out.update(flat(v, (*path, k)))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.update(flat(v, (*path, i)))
    else:
        out[path] = node
    return out


def context_for(task: Any, classes: int, features: int, tag: str = "") -> Any:
    """A plausible snapshot for the task: its registry columns, plus numeric feature columns for tabular. `tag` is put
    in front of every class and feature NAME so that two descriptions differ in their names as well as their sizes."""
    from omnitrain.domain.task_registry import ColumnSpec, SnapshotContext

    names = [f"{tag}class_{i}" for i in range(classes)]
    columns = list(task.columns)
    if task.modality == "tabular":
        columns += [ColumnSpec(name=f"{tag}feature_{i}", kind="scalar") for i in range(features)]
    uses_classes = task.annotation.requires_label_classes
    return SnapshotContext(
        columns=columns,
        label_class_names=names if uses_classes else [],
        class_counts={c: 10 for c in names} if uses_classes else None,
    )


def main() -> None:
    ensure_server_on_path()
    from omnitrain.domain.task_registry import TASK_REGISTRY
    from omnitrain.plugins.backends.registry import trainable_backends

    rows = []
    skipped = []
    for task in TASK_REGISTRY.values():
        for backend in trainable_backends(task):
            try:
                hp = backend.Hyperparameters()  # nothing chosen by the user
                small = backend.compile(task, context_for(task, 3, 4), hp)
                large = backend.compile(task, context_for(task, 6, 7, "alt_"), hp)
            except Exception as e:  # a pair that needs a bring-your-own model has no default config
                skipped.append({"task": task.id, "backend": backend.id, "reason": f"{type(e).__name__}: {e}"[:200]})
                continue
            text = yaml.safe_dump(small, sort_keys=False)
            a, b = flat(small), flat(large)
            derived = [p for p in a if p not in b or b[p] != a[p]]
            rows.append(
                {
                    "task": task.id,
                    "status": task.status,
                    "modality": task.modality,
                    "backend": backend.id,
                    "yamlLines": len([ln for ln in text.splitlines() if ln.strip()]),
                    "leafSettings": len(a),
                    "derivedFromData": len(derived),
                    "defaultDecisions": len(a) - len(derived),
                    "optionalKnobs": len(backend.hyperparameter_specs(task)),
                    "builtinModels": len(backend.models(task)),
                    # What the create-run request must carry besides the hyperparameters: a name and a snapshot.
                    "requiredInputs": 2,
                    "requiredHyperparameters": 0,
                }
            )
    n = len(rows)
    save(
        "e1_config_effort",
        {
            "rows": rows,
            "skipped": skipped,
            "pairs": n,
            "meanYamlLines": sum(r["yamlLines"] for r in rows) / n,
            "meanLeafSettings": sum(r["leafSettings"] for r in rows) / n,
            "minLeafSettings": min(r["leafSettings"] for r in rows),
            "maxLeafSettings": max(r["leafSettings"] for r in rows),
            "meanDerivedFromData": sum(r["derivedFromData"] for r in rows) / n,
            "meanDefaultDecisions": sum(r["defaultDecisions"] for r in rows) / n,
            "minDefaultDecisions": min(r["defaultDecisions"] for r in rows),
            "maxDefaultDecisions": max(r["defaultDecisions"] for r in rows),
            "meanOptionalKnobs": sum(r["optionalKnobs"] for r in rows) / n,
        },
    )
    for r in rows:
        print(
            f"  {r['task']:30s} {r['backend']:8s} lines={r['yamlLines']:3d} leaves={r['leafSettings']:3d} "
            f"fromData={r['derivedFromData']:3d} defaults={r['defaultDecisions']:3d} knobs={r['optionalKnobs']}"
        )
    for s in skipped:
        print("  skipped", s)


if __name__ == "__main__":
    main()
