"""E1b (RQ1, condition C3): is an invalid training configuration refused BEFORE a job is queued?

E1 shows that every trainable (task, backend) pair compiles with no hyperparameter chosen (condition C2). C3 asks the
opposite question: when a user DOES change something and gets it wrong, does the platform refuse it up front, or does
the run fail later on the GPU (or, worse, train with a silently corrected value)?

For every pair this script builds the invalid selections a form could send and runs them through exactly the two
checks that `services/training.queue_training` applies before it inserts a queued run:

  1. `backend.Hyperparameters.model_validate(...)`  (a pydantic ValidationError -> HTTP 422, nothing queued)
  2. `backend.compile(task, snapshot, selection)`   (ConfigError / ValueError / KeyError -> HTTP 400, nothing queued)

Invalid selections, per pair:
  * unknown   a hyperparameter name the backend does not declare (a typo, or a knob of another backend);
  * above     every numeric knob with a declared maximum, set to twice the maximum plus one;
  * below     every numeric knob with a declared minimum, set to the minimum minus one;
  * choice    every knob with a fixed list of choices, set to a value outside the list.

A selection counts as REFUSED if either check raises, ACCEPTED otherwise. An accepted invalid selection is reported
by name: it is either a gap in the platform's validation or a bound the form declares but the backend does not
enforce. The declared bounds are the ones the web form shows (`hyperparameter_specs`), so "invalid" here means
"outside what the form itself says is allowed".

Not measured: values that are inside the declared bounds but still bad for a dataset (a learning rate that diverges),
which no static check can catch; and the web form itself (it clamps inputs to the same bounds before sending).
"""

from typing import Any

from _common import save
from e1_config_effort import context_for, ensure_server_on_path


def attempts(specs: list[Any]) -> list[tuple[str, str, Any]]:
    """(kind, knob, value) for every invalid selection the specs allow us to build."""
    out: list[tuple[str, str, Any]] = [("unknown", "notAKnobOfThisBackend", 1)]
    for spec in specs:
        if spec.type in ("int", "float"):
            if spec.max is not None:
                value = spec.max * 2 + 1
                out.append(("above", spec.name, int(value) if spec.type == "int" else float(value)))
            if spec.min is not None:
                value = spec.min - 1
                out.append(("below", spec.name, int(value) if spec.type == "int" else float(value)))
        if spec.choices:
            out.append(("choice", spec.name, "__not_one_of_the_choices__"))
    return out


def refused(backend: Any, task: Any, selection: dict[str, Any]) -> tuple[bool, str]:
    from pydantic import ValidationError

    from omnitrain.plugins.backends.base import ConfigError

    try:
        hp = backend.Hyperparameters.model_validate(selection)
    except ValidationError as e:
        return True, "validation"
    try:
        backend.compile(task, context_for(task, 3, 4), hp)
    except (ConfigError, ValueError, KeyError):
        return True, "compile"
    return False, ""


def main() -> None:
    ensure_server_on_path()
    from omnitrain.domain.task_registry import TASK_REGISTRY
    from omnitrain.plugins.backends.registry import trainable_backends

    rows = []
    accepted: list[dict[str, Any]] = []
    for task in TASK_REGISTRY.values():
        for backend in trainable_backends(task):
            try:  # the same pairs as E1: a pair that needs a brought model has no default config to start from
                backend.compile(task, context_for(task, 3, 4), backend.Hyperparameters())
            except Exception:
                continue
            counts = {"attempts": 0, "refusedAtValidation": 0, "refusedAtCompile": 0, "accepted": 0}
            for kind, knob, value in attempts(backend.hyperparameter_specs(task)):
                counts["attempts"] += 1
                no, stage = refused(backend, task, {knob: value})
                if not no:
                    counts["accepted"] += 1
                    accepted.append({"task": task.id, "backend": backend.id, "kind": kind, "knob": knob, "value": value})
                elif stage == "validation":
                    counts["refusedAtValidation"] += 1
                else:
                    counts["refusedAtCompile"] += 1
            rows.append({"task": task.id, "backend": backend.id, **counts})

    total = sum(r["attempts"] for r in rows)
    save(
        "e1b_invalid_config",
        {
            "rows": rows,
            "pairs": len(rows),
            "attempts": total,
            "refused": sum(r["refusedAtValidation"] + r["refusedAtCompile"] for r in rows),
            "refusedAtValidation": sum(r["refusedAtValidation"] for r in rows),
            "refusedAtCompile": sum(r["refusedAtCompile"] for r in rows),
            "accepted": accepted,
        },
    )
    for r in rows:
        print(
            f"  {r['task']:24s} {r['backend']:8s} attempts={r['attempts']:3d} "
            f"validation={r['refusedAtValidation']:3d} compile={r['refusedAtCompile']:3d} accepted={r['accepted']}"
        )
    for a in accepted:
        print("  ACCEPTED", a)


if __name__ == "__main__":
    main()
