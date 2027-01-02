"""Reasoning models: token limits, token counts, cost, the token budget and remote servers. All made up and local."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from modelbench import llm_eval
from modelbench.__main__ import main

TASKS = llm_eval.load_tasks()[:10]
ANSWERS = {t["prompt"]: t["answer"] for t in TASKS}
THINKING = 100  # hidden tokens before each answer


class _Thinker(BaseHTTPRequestHandler):
    """'thinker' spends 100 tokens on hidden thinking, 'loud' streams it, 'busy' first says it has too many requests,
    'quiet' never reports tokens, 'azure' reports thinking the way gpt-oss-120b does there and 'moved' redirects."""
    seen: list = []
    busy: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append((req, self.headers["Authorization"]))
        name = req["model"]
        if name == "busy" and len(self.busy) < 2:
            self.busy.append(1)
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        if name in ("broken", "moved"):
            self.send_response(500 if name == "broken" else 302)
            self.send_header("Location", "http://127.0.0.1:9/")
            self.end_headers()
            return
        limit = req.get("max_completion_tokens") or req["max_tokens"]
        enough = limit > THINKING
        deltas = [{"reasoning_content": "hm"}] * 2 if name == "loud" else []
        if enough:
            deltas.append({"content": ANSWERS.get(req["messages"][-1]["content"], "?")})
        self.send_response(200)
        self.end_headers()
        for delta in deltas:
            self._send({"choices": [{"delta": delta}]})
        self._send({"choices": [{"delta": {}, "finish_reason": "stop" if enough else "length"}]})
        hidden = {"reasoning_tokens": min(THINKING, limit)}
        if name != "quiet":
            self._send({"choices": [], "usage": {
                "prompt_tokens": 50, "completion_tokens": THINKING + 5 if enough else limit,
                **(hidden if name == "azure" else {"completion_tokens_details": hidden})}})
        self.wfile.write(b"data: [DONE]\n\n")

    def _send(self, chunk):
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Thinker.seen, _Thinker.busy = [], []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Thinker)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_the_default_request_is_unchanged(server):
    llm_eval.OpenAIChat(server, "thinker").complete("x")
    body = _Thinker.seen[0][0]
    assert body["max_tokens"] == 64 and not {"max_completion_tokens", "reasoning_effort"} & set(body)


def test_a_reasoning_model_gets_its_own_limit_and_effort(server):
    llm_eval.OpenAIChat(server, "thinker", max_tokens=500, reasoning_effort="low").complete("x")
    body = _Thinker.seen[0][0]
    assert (body["max_completion_tokens"], body["reasoning_effort"]) == (500, "low") and "max_tokens" not in body


def test_a_small_limit_cuts_every_answer_off_and_the_report_says_so(server):
    rep = llm_eval.run(server, ["thinker"], TASKS, prices={"thinker": (0.15, 0.60)})
    m = rep["models"][0]
    assert (m["accuracy"], m["cut_off"], m["empty"], m["max_tokens"]) == (0.0, 10, 10, 64)
    assert m["cost_usd"] > 0 and m["cost_per_correct_usd"] is None  # paid for, and nothing was right
    assert "reached its limit of 64 tokens in 10 of 10" in llm_eval.to_markdown(rep)


def test_tokens_and_cost_per_correct_answer(server):
    rep = llm_eval.run(server, ["thinker"], TASKS, max_tokens=500, prices={"thinker": (0.15, 0.60)})
    m = rep["models"][0]
    assert (m["accuracy"], m["cut_off"]) == (1.0, 0)
    assert (m["input_tokens"], m["output_tokens"], m["reasoning_tokens"]) == (500, 1050, 1000)
    assert m["cost_usd"] == pytest.approx((500 * 0.15 + 1050 * 0.60) / 1e6)
    assert m["cost_per_correct_usd"] == pytest.approx(m["cost_usd"] / 10)
    assert rep["tokens_used_with_warmup"] == 11 * 155
    assert "1,050 (1,000)" in llm_eval.to_markdown(rep)


def test_no_cost_is_made_up(server):
    for prices, model in (({}, "thinker"), ({"quiet": (1.0, 1.0)}, "quiet")):
        m = llm_eval.run(server, [model], TASKS, max_tokens=500, prices=prices)["models"][0]
        assert m["cost_usd"] is None and m["cost_per_correct_usd"] is None


def test_hidden_thinking_does_not_inflate_the_speed(server):
    hidden = llm_eval.OpenAIChat(server, "thinker", max_tokens=500).complete(TASKS[0]["prompt"])
    loud = llm_eval.OpenAIChat(server, "loud", max_tokens=500).complete(TASKS[0]["prompt"])
    assert (hidden.decode_tokens, loud.decode_tokens) == (5, 105)
    assert loud.decode_s >= loud.total_s - loud.ttft_s  # from the first thought, not the first word


@pytest.mark.parametrize(("decode_s", "speed"), [(0.0002, None), (0.35, 20.0)])
def test_an_answer_in_one_piece_has_no_speed(decode_s, speed):
    class Client:
        model = "m"

        def complete(self, prompt):
            return llm_eval.Completion("42", 0.7, 0.7, 20, decode_s=decode_s, decode_tokens=8 if speed else 20)

    m = llm_eval.evaluate_model(Client(), TASKS).summary()
    assert m["decode_tok_per_s"] == (pytest.approx(speed) if speed else None)
    report = llm_eval.to_markdown({"tasks": 1, "endpoint": "x", "comparisons": [],
                                   "models": [{**m, "max_tokens": 64}]})
    assert ("has no decode speed" in report) is (speed is None)


def test_thinking_is_counted_where_azure_puts_it(server):
    m = llm_eval.run(server, ["azure"], TASKS, max_tokens=500)["models"][0]
    assert m["reasoning_tokens"] == THINKING * len(TASKS)


def test_the_budget_stops_before_sending(server):
    with pytest.raises(llm_eval.TokenBudgetReached, match="Nothing more was sent"):
        llm_eval.run(server, ["thinker"], TASKS, max_tokens=500, token_budget=2000)
    assert 0 < len(_Thinker.seen) < 11 and len(_Thinker.seen) * 155 <= 2000


def test_too_many_requests_waits_and_other_errors_do_not(server):
    budget = llm_eval.TokenBudget(5000)
    assert llm_eval.OpenAIChat(server, "busy", max_tokens=500, budget=budget).complete(TASKS[0]["prompt"]).text
    assert (len(_Thinker.seen), budget.used) == (3, 155)
    with pytest.raises(llm_eval.urllib.error.HTTPError):
        llm_eval.OpenAIChat(server, "broken").complete("x")
    assert len(_Thinker.seen) == 4


def test_a_redirect_does_not_take_the_key_along(server):
    with pytest.raises(llm_eval.urllib.error.HTTPError) as caught:
        llm_eval.OpenAIChat(server, "moved", api_key="made-up").complete("x")
    assert caught.value.code == 302


def test_an_earlier_run_joins_the_same_significance_tests(server):
    small = llm_eval.run(server, ["thinker"], TASKS)
    rep = llm_eval.run(server, ["loud"], TASKS, max_tokens=500, earlier=json.loads(json.dumps(small)))
    assert [(m["model"], m["max_tokens"]) for m in rep["models"]] == [("loud", 500), ("thinker", 64)]
    assert len(rep["comparisons"]) == 1 and rep["comparisons"][0]["significant"] is True
    with pytest.raises(ValueError, match="other tasks"):
        llm_eval.run(server, ["loud"], TASKS[:5], earlier=small)
    with pytest.raises(ValueError, match="already has"):
        llm_eval.run(server, ["thinker"], TASKS, earlier=small)


def test_the_command(server, tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    args = ["llm", "--base-url", server, "--limit", "10", "--report", str(tmp_path / "r.md")]
    assert main([*args, "--models", "thinker", "--out", str(first)]) == 0
    assert main([*args, "--models", "loud", "--out", str(second), "--max-tokens", "500", "--reasoning-effort", "low",
                 "--price", "loud=0.15,0.60", "--compare-with", str(first)]) == 0
    assert json.loads(second.read_text())["models"][0]["cost_usd"] > 0
    third = tmp_path / "c.json"
    assert main([*args, "--models", "loud", "--out", str(third), "--token-budget", "10"]) == 1
    assert not third.exists()


@pytest.mark.parametrize("url, extra", [
    ("https://made-up.openai.azure.com/openai/v1", []),
    ("https://made-up.openai.azure.com/openai/v1", ["--allow-remote"]),
    ("https://localhost.example/v1", ["--token-budget", "5"]),
    ("http://made-up.example/v1", ["--allow-remote", "--token-budget", "5"]),
])
def test_a_remote_server_must_be_allowed_and_have_a_budget(url, extra, monkeypatch):
    monkeypatch.setattr(llm_eval, "_open", lambda *a, **k: pytest.fail("something was sent"))
    with pytest.raises(SystemExit):
        main(["llm", "--base-url", url, "--models", "m", *extra])


@pytest.mark.parametrize("bad", ["m", "m=1", "=1,2", "m=1,x", "m=-1,2", "m=nan,1"])
def test_a_bad_price_is_refused(bad):
    with pytest.raises(SystemExit):
        main(["llm", "--base-url", "http://localhost/v1", "--models", "m", "--price", bad])


def test_only_an_approved_manual_run_can_reach_the_cloud():
    folder = Path(__file__).parents[1] / ".github" / "workflows"
    texts = {p.name: p.read_text() for p in folder.glob("*.yml")}
    assert [n for n, t in texts.items() if "--allow-remote" in t or "azure/login" in t] == ["cloud-benchmark.yml"]
    cloud = texts["cloud-benchmark.yml"]
    triggers = cloud[cloud.index("\non:"):cloud.index("\npermissions:")]
    assert "workflow_dispatch:" in triggers and not re.search(r"push|pull_request|schedule|workflow_run", triggers)
    job = cloud[cloud.index("\n  cloud:"):]
    assert "environment: azure-model" in job and "secrets." not in cloud
    assert cloud.count("id-token: write") == 1 and "id-token: write" in job
    assert "needs: approval" in cloud and "needs: local" in job
