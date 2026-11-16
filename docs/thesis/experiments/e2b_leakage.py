"""E2b (RQ2): what does fitting a scaler on the wrong rows cost?

The platform's rule is that a preprocessing op that learns statistics (standardize, min-max) fits on the TRAIN split
only, whatever splits it is then applied to. This experiment uses the platform's own ops
(`preprocessing.ops.tabular.Standardize` / `MinMax`) on three public tabular datasets shipped with scikit-learn
(no download) and compares, over many random splits:

  * train-only fit   the platform's rule
  * all-rows fit     the leak: statistics also see validation and test rows

For each it reports (a) how far the leaked statistics are from the honest ones, which is the leak itself and does
not depend on any model, and (b) the test accuracy of two simple classifiers, which is what a user would see. Small
training sets are used on purpose: that is where the statistics of the held-out rows matter most.

Inference. The question "is the accuracy effect material?" is decided before looking at the numbers, with a margin of
one percentage point (MARGIN_PTS): a leak "changes the test score" if the mean paired difference is non-zero AND at
least that large, and "makes no material difference" if the difference is shown to lie inside +-1 point (two one-sided
tests, TOST). Both families of tests (36 cells = 18 settings x 2 classifiers) are corrected with Holm's procedure.
A confidence interval that contains zero is NOT read as "no effect"; only the equivalence test can say that.
Caveat: the trials are random splits of one finite dataset, so they are not independent draws from a population;
the intervals describe how much the result moves from split to split, and are narrower than a population-level
interval would be.
"""

from typing import Any

import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from _common import ci95, mean, save, stdev

from omnitrain.plugins.preprocessing.ops.tabular import MinMax, Standardize

TRIALS = 200
MARGIN_PTS = 1.0  # smallest accuracy change (percentage points) that counts as material; fixed in advance
ALPHA = 0.05
TRAIN_SIZES = (20, 50, 100)
TEST_ROWS = 300
DATASETS = {"breast_cancer": load_breast_cancer, "wine": load_wine, "digits": load_digits}
OPS = {"standardize": Standardize, "min_max": MinMax}


def to_records(x: np.ndarray) -> list[dict[str, float]]:
    return [{f"c{j}": float(v) for j, v in enumerate(row)} for row in x]


def apply(op: Any, state: Any, records: list[dict[str, float]]) -> np.ndarray:
    params = op.Params()
    return np.array([[v for v in op.apply(r, params, state).values()] for r in records], dtype=float)


def stat_gap(op_name: str, honest: Any, leaked: Any) -> float:
    """Mean relative difference between the fitted statistics, over the columns both know."""
    gaps = []
    for key, a in honest.items():
        b = leaked.get(key)
        if b is None:
            continue
        # Standardize: (mean, std). MinMax: (lo, hi). Compare the scale term, which is what a held-out outlier moves.
        scale_a, scale_b = (a[1], b[1]) if op_name == "standardize" else (a[1] - a[0], b[1] - b[0])
        if scale_a > 0:
            gaps.append(abs(scale_b - scale_a) / scale_a)
    return mean(gaps)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values (step-down), in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def judge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach a verdict to every (cell, classifier): different from zero, equivalent to zero, or inconclusive."""
    tests: list[tuple[dict[str, Any], str, float, float]] = []  # (row, model, p_diff, p_equivalence)
    for r in rows:
        for model, gaps in r.pop("_trialGaps").items():
            n = len(gaps)
            m, sd = mean(gaps), stdev(gaps)
            se = sd / n**0.5 if n > 1 and sd > 0 else 1e-9
            p_diff = float(2 * stats.t.sf(abs(m / se), n - 1))
            p_low = float(stats.t.sf((m + MARGIN_PTS) / se, n - 1))  # H0: true difference <= -margin
            p_high = float(stats.t.cdf((m - MARGIN_PTS) / se, n - 1))  # H0: true difference >= +margin
            tests.append((r, model, p_diff, max(p_low, p_high)))
    adj_diff = holm([t[2] for t in tests])
    adj_equiv = holm([t[3] for t in tests])
    counts = {"material": 0, "different_but_small": 0, "equivalent_within_margin": 0, "inconclusive": 0}
    for (r, model, _, _), pd_, pe_ in zip(tests, adj_diff, adj_equiv, strict=True):
        gap = r[f"{model}GapPts"]
        if pd_ < ALPHA and abs(gap) >= MARGIN_PTS:
            verdict = "material"
        elif pe_ < ALPHA:
            verdict = "equivalent_within_margin"
        elif pd_ < ALPHA:
            verdict = "different_but_small"
        else:
            verdict = "inconclusive"
        counts[verdict if verdict in counts else "inconclusive"] += 1
        r[f"{model}Verdict"] = verdict
        r[f"{model}AdjP"] = {"different": pd_, "equivalent": pe_}
    return {"tests": len(tests), "counts": counts}


def main() -> None:
    rows = []
    for ds_name, loader in DATASETS.items():
        data = loader()
        x_all, y_all = data.data, data.target
        rec_all = to_records(x_all)
        for op_name, op in OPS.items():
            for n_train in TRAIN_SIZES:
                acc_gap: dict[str, list[float]] = {"logreg": [], "knn": []}
                gaps: list[float] = []
                better = worse = 0
                for trial in range(TRIALS):
                    rng = np.random.default_rng(1000 * n_train + trial)
                    order = rng.permutation(len(x_all))
                    # The "snapshot" of this trial: n_train training rows and up to TEST_ROWS held-out rows.
                    tr, te = order[:n_train], order[n_train : n_train + TEST_ROWS]
                    if len(set(y_all[tr])) < len(set(y_all)):
                        continue  # a split missing a class cannot be fitted by the classifier
                    rec_tr = [rec_all[i] for i in tr]
                    rec_te = [rec_all[i] for i in te]
                    honest = op.fit(rec_tr)
                    leaked = op.fit(rec_tr + rec_te)
                    gaps.append(stat_gap(op_name, honest, leaked))
                    scores: dict[str, list[float]] = {"logreg": [], "knn": []}
                    for state in (honest, leaked):
                        x_tr, x_te = apply(op, state, rec_tr), apply(op, state, rec_te)
                        scores["logreg"].append(float(LogisticRegression(max_iter=2000).fit(x_tr, y_all[tr]).score(x_te, y_all[te])))
                        scores["knn"].append(float(KNeighborsClassifier(n_neighbors=3).fit(x_tr, y_all[tr]).score(x_te, y_all[te])))
                    for model_name in scores:
                        acc_gap[model_name].append(scores[model_name][1] - scores[model_name][0])
                    d = acc_gap["logreg"][-1]
                    better += d > 0
                    worse += d < 0
                n = len(gaps)
                rows.append(
                    {
                        "dataset": ds_name,
                        "op": op_name,
                        "trainSize": n_train,
                        "trials": n,
                        "meanStatGapPct": 100 * mean(gaps),
                        "logregGapPts": 100 * mean(acc_gap["logreg"]),
                        "logregGapCi": 100 * ci95(acc_gap["logreg"]),
                        "knnGapPts": 100 * mean(acc_gap["knn"]),
                        "knnGapCi": 100 * ci95(acc_gap["knn"]),
                        "leakLooksBetter": better,
                        "leakLooksWorse": worse,
                        "_trialGaps": {m: [100 * g for g in acc_gap[m]] for m in acc_gap},
                    }
                )
                r = rows[-1]
                print(
                    f"  {ds_name:14s} {op_name:11s} n={n_train:3d} trials={n:3d} stat gap {r['meanStatGapPct']:5.1f}%  "
                    f"logreg {r['logregGapPts']:+.2f}±{r['logregGapCi']:.2f} pts  knn {r['knnGapPts']:+.2f}±{r['knnGapCi']:.2f} pts"
                )
    verdicts = judge(rows)
    save(
        "e2b_leakage",
        {
            "rows": rows,
            "inference": verdicts,
            "marginPts": MARGIN_PTS,
            "alpha": ALPHA,
            "trialsPerCell": TRIALS,
            "testRows": TEST_ROWS,
            "maxAbsLogregGapPts": max(abs(r["logregGapPts"]) for r in rows),
            "maxAbsKnnGapPts": max(abs(r["knnGapPts"]) for r in rows),
            "maxStatGapPct": max(r["meanStatGapPct"] for r in rows),
            "minStatGapPct": min(r["meanStatGapPct"] for r in rows),
        },
    )


if __name__ == "__main__":
    main()
