"""E2c (RQ2): what happens if an export takes its class list from the database?

A classifier outputs an INDEX. Which class that index means is decided by the trainer. The platform has two ways:

  * the scikit-learn backend keeps whatever order the fitted estimator has: `classes_`, the SORTED unique labels
    (`names.json` records it);
  * the PyTorch backend encodes labels in the order of the snapshot's class list (`SnapshotContext.label_class_names`),
    which is the order the user created the classes in, and records that list in `names.json` too.

The `label_classes` table lists the classes in the order the user created them. So a class list read from the database
is right for the PyTorch backend only while the table has not changed since the snapshot, and right for scikit-learn
only if the user happened to create the classes in alphabetical order. This experiment asks how wrong a database-sourced
list would be in each case, which is why the platform reads the list from the trained model's own metadata.

For K classes and several ways a user might create (or later reorder) the classes, count

  * how often the two lists are identical (the bug would go unnoticed), and
  * what share of predictions would be shown under the wrong class name, assuming a perfect model: the share of rows
    whose true class sits at an index the database list names differently.

No model is trained. The scikit-learn order is NOT assumed: it is read from a real fit of the platform's own
estimator on a tiny table (`estimators.build_estimator`), which `main` checks against `sorted(...)` once per K, and the
simulation then uses the sort (a fit per trial would take minutes for nothing).
"""

import numpy as np
import pandas as pd
from _common import ROOT, ci95, mean, save

TRIALS = 500
CLASS_COUNTS = (2, 3, 5, 10, 20, 50)
ROWS = 2000

# How the database list can relate to the order the user typed the classes in (the order of the snapshot's list):
#   as_created                the list is exactly as typed: nothing has changed since the snapshot
#   alphabetical              the list comes back sorted by name
#   reordered_after_snapshot  the classes were reordered or renamed after the snapshot, which we model as a new random order
SCENARIOS = ("as_created", "alphabetical", "reordered_after_snapshot")


def ensure_server_on_path() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "server"))


def sklearn_order(names: list[str]) -> list[str]:
    return sorted(names)


def check_against_the_platform_estimator(k: int) -> None:
    """The scikit-learn backend's class order is `classes_` of its fitted pipeline; make sure it is the sort."""
    from omnitrain.plugins.backends.scikit import estimators

    rng = np.random.default_rng(k)
    names = [f"class_{int(i):02d}" for i in rng.permutation(k)]
    labels = [names[i % k] for i in range(4 * k)]
    frame = pd.DataFrame({"x": rng.normal(size=len(labels))})
    config = {"task": "classify", "model": "logistic_regression", "params": {}, "seed": 0}
    estimator = estimators.build_estimator(config)
    estimator.fit(frame, labels)
    assert [str(c) for c in estimators.final_estimator(estimator).classes_] == sorted(names)


def main() -> None:
    """For each K and each way the database list may relate to the model's, how often do they differ and what share of
    (perfect) predictions would carry the wrong name?

    When two lists are unrelated permutations the result is a property of permutations: a class is named correctly
    with probability 1/K, so the expected share of wrong names is 1 - 1/K, reported next to the measurement. What the
    simulation adds is WHICH pairs are unrelated: for scikit-learn the list as typed is unrelated to the sorted order
    the model uses; for PyTorch the list as typed is the model's own order, and only a later change breaks it."""
    ensure_server_on_path()
    rows = []
    for k in CLASS_COUNTS:
        check_against_the_platform_estimator(k)
        for backend in ("sklearn", "pytorch"):
            for scenario in SCENARIOS:
                identical = 0
                mislabeled: list[float] = []
                for trial in range(TRIALS):
                    rng = np.random.default_rng(100_000 * k + trial)
                    names = [f"class_{i:02d}" for i in range(k)]
                    weights = rng.dirichlet(np.ones(k))  # how common each class is in the snapshot
                    labels = list(rng.choice(names, size=ROWS, p=weights))
                    for name in names:  # every class appears at least once, as a snapshot's classes do
                        if name not in labels:
                            labels.append(name)
                    counts = pd.Series(labels).value_counts()
                    created = list(rng.permutation(names))  # the order the user typed the classes in
                    # The model's order: scikit-learn sorts; PyTorch takes the snapshot's list, i.e. the creation order.
                    model_order = sklearn_order(names) if backend == "sklearn" else created
                    # The database list at the time of the export, relative to the creation order.
                    if scenario == "as_created":
                        db_order = list(created)
                    elif scenario == "alphabetical":
                        db_order = sorted(names)
                    else:
                        db_order = list(rng.permutation(names))
                    index_of = {name: i for i, name in enumerate(model_order)}
                    # A perfect model predicts the true class's index. Read that index in the database's list instead.
                    wrong = [name for name in names if db_order[index_of[name]] != name]
                    identical += not wrong
                    mislabeled.append(float(sum(counts[name] for name in wrong) / len(labels)))
                rows.append(
                    {
                        "backend": backend,
                        "classes": k,
                        "scenario": scenario,
                        "trials": TRIALS,
                        "identicalOrderPct": 100 * identical / TRIALS,
                        "meanMislabeledPct": 100 * mean(mislabeled),
                        "mislabeledCi": 100 * ci95(mislabeled),
                        "randomExpectedMislabeledPct": 100 * (1 - 1 / k),
                    }
                )
                r = rows[-1]
                print(
                    f"  K={k:2d} {backend:8s} {scenario:22s} identical {r['identicalOrderPct']:5.1f}%  "
                    f"mislabeled {r['meanMislabeledPct']:5.1f}% ± {r['mislabeledCi']:.1f}  "
                    f"(random expectation {r['randomExpectedMislabeledPct']:.1f}%)"
                )
    save("e2c_label_order", {"rows": rows, "rowsPerTrial": ROWS, "scenarios": list(SCENARIOS)})


if __name__ == "__main__":
    main()
