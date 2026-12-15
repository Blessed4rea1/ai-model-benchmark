import copy

import numpy as np
import pytest

from modelbench import metrics, runner
from modelbench.adapters import HTTPModel, default_zoo
from modelbench.report import to_markdown
from modelbench.serve import serve_in_background


def test_ece_perfectly_calibrated_is_zero():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert metrics.expected_calibration_error([0, 1], proba) == pytest.approx(0.0)


def test_ece_overconfident_wrong_is_high():
    proba = np.array([[0.99, 0.01]] * 10)
    assert metrics.expected_calibration_error([1] * 10, proba) > 0.9


def test_latency_keys_and_order():
    lat = metrics.latency(lambda b: b.sum(), np.ones((50, 4)), batch_size=5)
    assert lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"] and lat["throughput_sps"] > 0


def test_peak_memory_detects_allocation():
    assert metrics.peak_memory_mb(lambda: bytearray(8 * 2 ** 20)) > 7


def test_evaluate_record_has_all_metrics():
    rec = runner.evaluate(default_zoo()["logreg"], "iris")
    for k in ("accuracy", "macro_f1", "ece", "p95_ms@bs1", "throughput_sps@bs32",
              "infer_peak_mb", "acc_noise_0.5", "size_kb", "train_s"):
        assert k in rec.metrics
    assert rec.metrics["accuracy"] > 0.85


def test_noise_degrades_accuracy():
    m = runner.evaluate(default_zoo()["logreg"], "breast_cancer").metrics
    assert m["acc_noise_0.5"] <= m["accuracy"] + 1e-9


def test_suite_leaderboard_and_report():
    zoo = default_zoo()
    run = runner.run_suite({k: zoo[k] for k in ("logreg", "knn")}, ["iris", "wine"])
    lb = runner.leaderboard(run)
    assert {r["model"] for r in lb} == {"logreg", "knn"}
    assert lb[0]["score"] >= lb[1]["score"]
    assert "Leaderboard" in to_markdown(run)


def test_regression_gate():
    zoo = default_zoo()
    base = runner.run_suite({"logreg": zoo["logreg"]}, ["iris"])
    assert runner.regression_gate(base, base) == []
    worse = copy.deepcopy(base)
    worse["records"][0]["metrics"]["accuracy"] -= 0.10
    worse["records"][0]["metrics"]["acc_ci_high"] = worse["records"][0]["metrics"]["accuracy"] + 0.01
    assert len(runner.regression_gate(worse, base)) == 1


def test_http_model_matches_local():
    Xtr, Xte, ytr, yte = runner.load_dataset("iris")
    local = default_zoo()["random_forest"].fit(Xtr, ytr)
    srv, url = serve_in_background(local)
    try:
        remote = HTTPModel("rf_api", url)
        assert (remote.predict(Xte) == local.predict(Xte)).all()
        assert remote.predict_proba(Xte).shape == (len(Xte), 3)
    finally:
        srv.shutdown()
