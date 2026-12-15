"""Statistics for model comparison: is model A *really* better than model B?

* ``bootstrap_ci``        percentile bootstrap CI for any per-example metric
* ``mcnemar``             exact McNemar test on paired correct/incorrect outcomes
* ``paired_bootstrap``    CI for the accuracy difference A - B on the same examples
* ``holm``                Holm-Bonferroni correction across many pairwise tests
* ``repeated_splits``     training variance across random train/test splits

Accuracy differences of a point or two on a few hundred test examples are often
noise. These tools report uncertainty alongside every number.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of a per-example metric (e.g. 0/1 correctness)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


@dataclass
class McNemar:
    b: int        # A correct, B wrong
    c: int        # A wrong, B correct
    p_value: float

    @property
    def winner(self) -> str:
        return "A" if self.b > self.c else "B" if self.c > self.b else "tie"


def mcnemar(correct_a, correct_b) -> McNemar:
    """Exact (binomial) McNemar test. Only the discordant pairs carry information."""
    a = np.asarray(correct_a, bool)
    b_ = np.asarray(correct_b, bool)
    if a.shape != b_.shape:
        raise ValueError("paired outcomes must have the same length")
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return McNemar(b, c, 1.0)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return McNemar(b, c, min(1.0, p))


def paired_bootstrap(correct_a, correct_b, n_boot: int = 2000, alpha: float = 0.05,
                     seed: int = 0) -> tuple[float, float, float]:
    """(diff, low, high) for accuracy(A) - accuracy(B), resampling the same examples for both."""
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    return bootstrap_ci(d, n_boot, alpha, seed)


def holm(p_values: dict, alpha: float = 0.05) -> dict:
    """Holm-Bonferroni step-down: {key: (adjusted_p, significant)} controlling family-wise error."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        sig = (not stop) and adj <= alpha
        stop = stop or not sig
        out[k] = (adj, sig)
    return out


def repeated_splits(model_factory, X, y, n: int = 5, test_size: float = 0.25, seed: int = 0) -> dict:
    """Mean/std accuracy over ``n`` stratified random splits (variance due to data + training)."""
    from sklearn.model_selection import StratifiedShuffleSplit
    accs = []
    for tr, te in StratifiedShuffleSplit(n_splits=n, test_size=test_size, random_state=seed).split(X, y):
        m = model_factory().fit(X[tr], y[tr])
        accs.append(float((m.predict(X[te]) == y[te]).mean()))
    a = np.asarray(accs)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if n > 1 else 0.0, "runs": accs}


def compare_models(outcomes: dict[str, np.ndarray], alpha: float = 0.05) -> list[dict]:
    """All pairwise McNemar tests with Holm correction. ``outcomes`` maps model -> 0/1 correctness."""
    names = sorted(outcomes)
    tests, rows = {}, {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t = mcnemar(outcomes[a], outcomes[b])
            d = paired_bootstrap(outcomes[a], outcomes[b])
            tests[(a, b)] = t.p_value
            rows[(a, b)] = {"a": a, "b": b, "acc_diff": d[0], "diff_ci": (d[1], d[2]),
                            "discordant": (t.b, t.c), "p_value": t.p_value}
    for k, (adj, sig) in holm(tests, alpha).items():
        rows[k].update(p_holm=adj, significant=sig)
    return sorted(rows.values(), key=lambda r: r["p_value"])
