"""Benchmark orchestration, leaderboard ranking and CI regression gating."""
from __future__ import annotations

import json
import platform
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_classification
from sklearn.model_selection import train_test_split

from . import metrics
from .adapters import ModelAdapter, default_zoo
from .stats import bootstrap_ci, compare_models


def load_dataset(name: str, seed: int = 0):
    loaders = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer,
               "digits": load_digits}
    if name in loaders:
        d = loaders[name]()
        X, y = d.data, d.target
    elif name == "synthetic_hard":
        X, y = make_classification(3000, 30, n_informative=8, n_redundant=6, n_classes=4,
                                   class_sep=0.8, flip_y=0.03, random_state=seed)
    else:
        raise ValueError(f"unknown dataset {name!r}")
    return train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)


DATASETS = ["iris", "wine", "breast_cancer", "digits", "synthetic_hard"]


@dataclass
class Record:
    model: str
    dataset: str
    metrics: dict[str, float] = field(default_factory=dict)
    correct: list[int] = field(default_factory=list)  # per-test-example 0/1, for paired statistics


def evaluate(model: ModelAdapter, dataset: str, seed: int = 0, train: bool = True,
             batch_sizes: Iterable[int] = (1, 32)) -> Record:
    Xtr, Xte, ytr, yte = load_dataset(dataset, seed)
    m: dict[str, float] = {}
    if train:
        t0 = time.perf_counter()
        m["train_peak_mb"] = metrics.peak_memory_mb(model.fit, Xtr, ytr)
        m["train_s"] = time.perf_counter() - t0
    pred = model.predict(Xte)
    m.update(metrics.quality(yte, pred))
    correct = (np.asarray(pred) == np.asarray(yte)).astype(int)
    _, lo, hi = bootstrap_ci(correct, seed=seed)
    m["acc_ci_low"], m["acc_ci_high"] = lo, hi
    proba = model.predict_proba(Xte)
    if proba is not None:
        m["ece"] = metrics.expected_calibration_error(yte, proba)
    for bs in batch_sizes:
        lat = metrics.latency(model.predict, Xte, batch_size=bs)
        m.update({f"{k}@bs{bs}": v for k, v in lat.items()})
    m["infer_peak_mb"] = metrics.peak_memory_mb(model.predict, Xte)
    m.update(metrics.robustness(model.predict, Xte, yte, seed=seed))
    if (sz := model.size_bytes()) is not None:
        m["size_kb"] = sz / 1024
    return Record(model.name, dataset, m, correct.tolist())


def run_suite(models: dict[str, ModelAdapter] | None = None,
              datasets: Iterable[str] = DATASETS, seed: int = 0) -> dict:
    models = models or default_zoo(seed)
    records: list[Record] = []
    for ds in datasets:
        for model in models.values():
            records.append(evaluate(model, ds, seed))
    return {"run_id": uuid.uuid4().hex[:8], "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "env": {"python": platform.python_version(), "machine": platform.machine(),
                    "numpy": np.__version__},
            "records": [r.__dict__ for r in records]}


def leaderboard(run: dict, w_acc: float = 0.6, w_lat: float = 0.2, w_rob: float = 0.2) -> list[dict]:
    """Composite score per model: normalised accuracy, latency (lower is better) and robustness,
    averaged over datasets."""
    by_model: dict[str, list[dict]] = {}
    for r in run["records"]:
        by_model.setdefault(r["model"], []).append(r["metrics"])
    rows = []
    for model, ms in by_model.items():
        rows.append({"model": model,
                     "accuracy": float(np.mean([m["accuracy"] for m in ms])),
                     "p95_ms": float(np.mean([m["p95_ms@bs1"] for m in ms])),
                     "robust_acc": float(np.mean([m["acc_noise_0.3"] for m in ms])),
                     "size_kb": float(np.mean([m.get("size_kb", 0) for m in ms]))})

    def norm(vals, invert=False):
        lo, hi = min(vals), max(vals)
        out = [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in vals]
        return [1 - o for o in out] if invert else out

    a = norm([r["accuracy"] for r in rows])
    lat = norm([r["p95_ms"] for r in rows], invert=True)
    rb = norm([r["robust_acc"] for r in rows])
    for r, x, y, z in zip(rows, a, lat, rb, strict=True):
        r["score"] = round(w_acc * x + w_lat * y + w_rob * z, 4)
    return sorted(rows, key=lambda r: r["score"], reverse=True)


def regression_gate(current: dict, baseline: dict, max_acc_drop: float = 0.02,
                    max_latency_ratio: float = 1.5) -> list[str]:
    """Return a list of violations (empty = pass). Intended for CI: block a model
    release when quality drops or latency regresses against the stored baseline."""
    base = {(r["model"], r["dataset"]): r["metrics"] for r in baseline["records"]}
    problems = []
    for r in current["records"]:
        b = base.get((r["model"], r["dataset"]))
        if not b:
            continue
        m = r["metrics"]
        drop = b["accuracy"] - m["accuracy"]
        # regression = a drop larger than the tolerance AND outside the current run's 95% CI
        significant = m.get("acc_ci_high", m["accuracy"]) < b["accuracy"]
        if drop > max_acc_drop and significant:
            problems.append(f"{r['model']}/{r['dataset']}: accuracy {b['accuracy']:.3f} -> {m['accuracy']:.3f}")
        if m["p95_ms@bs1"] > b["p95_ms@bs1"] * max_latency_ratio and m["p95_ms@bs1"] > 1.0:
            problems.append(f"{r['model']}/{r['dataset']}: p95 latency "
                            f"{b['p95_ms@bs1']:.2f}ms -> {m['p95_ms@bs1']:.2f}ms")
    return problems


def significance(run: dict, dataset: str, alpha: float = 0.05) -> list[dict]:
    """Pairwise McNemar + Holm on one dataset: which accuracy gaps are real?"""
    outcomes = {r["model"]: np.asarray(r["correct"]) for r in run["records"]
                if r["dataset"] == dataset and r.get("correct")}
    return compare_models(outcomes, alpha)


def save(run: dict, path: str):
    with open(path, "w") as fh:
        json.dump(run, fh, indent=2)


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)
