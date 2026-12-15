"""Tests for v0.2: statistics, statistical gate, ONNX formats, LLM evaluation harness."""
import copy
import json
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from modelbench import llm_eval, runner, stats
from modelbench.adapters import default_zoo


# ------------------------------------------------------------------ stats
def test_mcnemar_reference_value():
    # b=10, c=2: exact two-sided binomial p = 0.0386 (matches statsmodels' exact McNemar)
    a = [1] * 10 + [0] * 2 + [1] * 50
    b = [0] * 10 + [1] * 2 + [1] * 50
    t = stats.mcnemar(a, b)
    assert (t.b, t.c) == (10, 2) and t.p_value == pytest.approx(0.0386, abs=1e-4) and t.winner == "A"
    assert stats.mcnemar([1, 0], [1, 0]).p_value == 1.0
    with pytest.raises(ValueError):
        stats.mcnemar([1], [1, 0])


def test_holm_step_down():
    out = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"] == (pytest.approx(0.03), True)
    assert out["c"][1] is False and out["b"][1] is False  # stops at first non-rejection
    assert out["b"][0] >= out["c"][0]                     # adjusted p-values are monotone


def test_bootstrap_ci_contains_truth_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = rng.random(100) < 0.7
    large = rng.random(5000) < 0.7
    m, lo, hi = stats.bootstrap_ci(small)
    assert lo < 0.7 < hi
    _, lo2, hi2 = stats.bootstrap_ci(large)
    assert (hi2 - lo2) < (hi - lo) / 3


def test_repeated_splits_reports_variance():
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    X, y = load_iris(return_X_y=True)
    r = stats.repeated_splits(lambda: LogisticRegression(max_iter=500), X, y, n=4)
    assert len(r["runs"]) == 4 and 0.8 < r["mean"] <= 1 and r["std"] >= 0


@pytest.fixture(scope="module")
def run_two():
    z = default_zoo()
    return runner.run_suite({"logreg": z["logreg"], "knn": z["knn"]}, ["iris", "synthetic_hard"])


def test_records_carry_per_example_outcomes_and_ci(run_two):
    rec = run_two["records"][0]
    assert set(rec["correct"]) <= {0, 1} and len(rec["correct"]) > 10
    m = rec["metrics"]
    assert m["acc_ci_low"] <= m["accuracy"] <= m["acc_ci_high"]


def test_significance_table(run_two):
    rows = runner.significance(run_two, "synthetic_hard")
    assert len(rows) == 1 and {"p_value", "p_holm", "significant", "diff_ci"} <= set(rows[0])


def test_gate_ignores_drops_inside_noise_but_catches_real_regressions(run_two):
    base = copy.deepcopy(run_two)
    noisy = copy.deepcopy(run_two)
    r = noisy["records"][0]["metrics"]
    r["accuracy"] -= 0.03                       # bigger than tolerance...
    r["acc_ci_high"] = r["accuracy"] + 0.08     # ...but the CI still covers the baseline
    assert runner.regression_gate(noisy, base, max_acc_drop=0.02, max_latency_ratio=1e9) == []
    real = copy.deepcopy(run_two)
    m = real["records"][0]["metrics"]
    m["accuracy"] -= 0.10
    m["acc_ci_high"] = m["accuracy"] + 0.02     # CI excludes the baseline: significant
    assert len(runner.regression_gate(real, base, max_acc_drop=0.02, max_latency_ratio=1e9)) == 1


# ------------------------------------------------------------------- ONNX
onnx_backend = pytest.importorskip("modelbench.onnx_backend")
pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")


@pytest.fixture(scope="module")
def digits():
    return runner.load_dataset("digits")


@pytest.mark.parametrize("name", ["logreg", "mlp", "random_forest"])
def test_onnx_fp32_is_prediction_identical(name, digits):
    warnings.filterwarnings("ignore")
    Xtr, Xte, ytr, yte = digits
    rows = {r["format"]: r for r in onnx_backend.compare_formats(default_zoo()[name], Xtr, ytr, Xte, yte)}
    assert rows["onnx-fp32"]["agreement"] == 1.0
    assert rows["onnx-fp32"]["accuracy"] == rows["sklearn"]["accuracy"]
    assert rows["onnx-fp32"]["size_kb"] < rows["sklearn"]["size_kb"]


def test_int8_quantisation_shrinks_mlp_and_keeps_accuracy(digits):
    warnings.filterwarnings("ignore")
    Xtr, Xte, ytr, yte = digits
    rows = {r["format"]: r for r in onnx_backend.compare_formats(default_zoo()["mlp"], Xtr, ytr, Xte, yte)}
    q, f = rows["onnx-int8"], rows["onnx-fp32"]
    assert q["size_kb"] < 0.6 * f["size_kb"]
    assert q["agreement"] > 0.98 and abs(q["accuracy"] - f["accuracy"]) < 0.02


def test_int8_reports_na_for_ml_domain_graphs(digits):
    warnings.filterwarnings("ignore")
    Xtr, Xte, ytr, yte = digits
    rows = {r["format"]: r for r in onnx_backend.compare_formats(default_zoo()["logreg"], Xtr, ytr, Xte, yte)}
    assert rows["onnx-int8"]["error"].startswith("n/a")


# --------------------------------------------------------------------- LLM
@pytest.mark.parametrize("answer,scorer,output,ok", [
    ("42", "numeric", "17 + 25 = 42.", True), ("42", "numeric", "**42**", True), ("42", "numeric", "41", False),
    ("5555", "numeric", "5,555", True), ("Brasilia", "contains", "Brasília", True),
    ("Rome", "contains", "Romeo", False), ("4", "contains", "14", False),
    ("tenalp", "exact", '"tenalp"', True), ("tenalp", "exact", "tenalp is it", False),
])
def test_scorers(answer, scorer, output, ok):
    assert llm_eval.score({"answer": answer, "scorer": scorer}, output) is ok


def test_bundled_tasks_are_well_formed():
    tasks = llm_eval.load_tasks()
    assert len(tasks) == 40 and len({t["id"] for t in tasks}) == 40
    assert all(llm_eval.score(t, t["answer"]) for t in tasks)  # the reference answer always scores correct


class _FakeLLM(BaseHTTPRequestHandler):
    """Streams SSE like an OpenAI-compatible server. 'good' answers correctly, 'bad' says 'unknown'."""
    answers = {t["prompt"]: t["answer"] for t in llm_eval.load_tasks()}

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["messages"][-1]["content"]
        text = self.answers.get(prompt, "?") if req["model"] == "good" else "unknown"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.01)  # time to first token
        for piece in [text[: len(text) // 2], text[len(text) // 2:]]:
            chunk = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.005)
        if req["model"] == "good":  # only one model reports usage: the other path estimates tokens
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 3}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def fake_llm():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_streaming_client_measures_ttft(fake_llm):
    c = llm_eval.OpenAIChat(fake_llm, "good").complete(llm_eval.load_tasks()[0]["prompt"])
    assert c.text == "42" and 0.005 < c.ttft_s <= c.total_s and c.output_tokens == 3 and not c.tokens_estimated
    c2 = llm_eval.OpenAIChat(fake_llm, "bad").complete("x")
    assert c2.tokens_estimated and c2.output_tokens == 2


def test_end_to_end_comparison(fake_llm):
    tasks = llm_eval.load_tasks()[:20]
    rep = llm_eval.run(fake_llm, ["good", "bad"], tasks)
    by = {m["model"]: m for m in rep["models"]}
    assert by["good"]["accuracy"] == 1.0 and by["bad"]["accuracy"] == 0.0
    assert by["good"]["ttft_p50_ms"] > 5 and by["good"]["decode_tok_per_s"] > 0
    assert rep["comparisons"][0]["significant"] is True
    md = llm_eval.to_markdown(rep)
    assert "TTFT" in md and "McNemar" in md


def test_cli_llm(fake_llm, tmp_path):
    from modelbench.__main__ import main
    out = tmp_path / "llm.json"
    assert main(["llm", "--base-url", fake_llm, "--models", "good", "--limit", "5",
                 "--out", str(out), "--report", str(tmp_path / "r.md")]) == 0
    assert json.loads(out.read_text())["models"][0]["n"] == 5
