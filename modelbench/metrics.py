"""Quality, efficiency and reliability metrics."""
from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def quality(y_true, y_pred) -> dict[str, float]:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def expected_calibration_error(y_true, proba, bins: int = 10) -> float:
    """ECE: how far predicted confidence is from observed accuracy."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def latency(fn: Callable, X, batch_size: int = 1, repeats: int = 3,
            max_batches: int = 200) -> dict[str, float]:
    """Per-batch latency percentiles (ms) and throughput (samples/s)."""
    X = np.asarray(X)
    batches = [X[i:i + batch_size] for i in range(0, len(X), batch_size)][:max_batches]
    fn(batches[0])  # warm-up
    times = []
    for _ in range(repeats):
        for b in batches:
            t0 = time.perf_counter()
            fn(b)
            times.append(time.perf_counter() - t0)
    t = np.array(times) * 1e3
    samples = sum(len(b) for b in batches) * repeats
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)),
            "throughput_sps": float(samples / (t.sum() / 1e3))}


def peak_memory_mb(fn: Callable, *args) -> float:
    """Peak Python-heap allocation during ``fn(*args)`` (tracemalloc)."""
    tracemalloc.start()
    try:
        fn(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 2 ** 20


def robustness(predict: Callable, X, y, sigmas: Sequence[float] = (0.1, 0.3, 0.5),
               seed: int = 0) -> dict[str, float]:
    """Accuracy under Gaussian feature noise scaled to each feature's std (covariate shift)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    std = X.std(axis=0) + 1e-12
    return {f"acc_noise_{s}": float(accuracy_score(y, predict(X + rng.normal(0, s, X.shape) * std)))
            for s in sigmas}
