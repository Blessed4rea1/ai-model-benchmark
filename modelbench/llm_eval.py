"""LLM evaluation over any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, llama.cpp, LM Studio).

For every task the client *streams* the completion, so it measures what users feel:
* TTFT: time to first token
* end-to-end latency, and output tokens per second (decode speed)
* accuracy per category, with bootstrap 95% CIs, and pairwise McNemar tests between models

The bundled task set (``data/llm_tasks.jsonl``, 40 items) covers arithmetic, word problems,
facts, JSON field extraction and string manipulation, each with a deterministic scorer.
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .stats import bootstrap_ci, compare_models

SYSTEM = "You are a precise assistant. Reply with only the final answer, no explanation."
TASKS = os.path.join(os.path.dirname(__file__), "data", "llm_tasks.jsonl")


def load_tasks(path: str = TASKS) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ------------------------------------------------------------------ scoring
def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()  # Brasília -> Brasilia
    return re.sub(r"[\s\.\,\!\"'`*]+$", "", re.sub(r"^[\s\"'`*]+", "", s)).strip().lower()


_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def score(task: dict, output: str) -> bool:
    out, ans = normalize(output), normalize(task["answer"])
    kind = task.get("scorer", "exact")
    if kind == "exact":
        return out == ans
    if kind == "contains":
        return re.search(rf"(?<![a-z0-9]){re.escape(ans)}(?![a-z0-9])", out) is not None
    if kind == "numeric":
        nums = _NUM.findall(out.replace(",", ""))
        if not nums:
            return False
        # the answer is usually the last number in the reply ("17 + 25 = 42")
        return abs(float(nums[-1]) - float(ans)) < 1e-6
    raise ValueError(f"unknown scorer {kind!r}")


# ------------------------------------------------------------------- client
@dataclass
class Completion:
    text: str
    ttft_s: float
    total_s: float
    output_tokens: int
    tokens_estimated: bool = False


class OpenAIChat:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120,
                 max_tokens: int = 64):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_tokens = model, timeout, max_tokens
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "none")

    def complete(self, prompt: str) -> Completion:
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": self.max_tokens, "stream": True,
                           "stream_options": {"include_usage": True},
                           "messages": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json",
                                                      "Authorization": f"Bearer {self.key}"})
        t0 = time.perf_counter()
        ttft, parts, usage_tokens, chunks = None, [], None, 0
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage_tokens = msg["usage"].get("completion_tokens")
                for ch in msg.get("choices", []):
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(delta)
                        chunks += 1
        total = time.perf_counter() - t0
        return Completion("".join(parts), ttft if ttft is not None else total, total,
                          usage_tokens if usage_tokens is not None else chunks, usage_tokens is None)


# --------------------------------------------------------------- evaluation
@dataclass
class ModelResult:
    model: str
    correct: list[int] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    ttft: list[float] = field(default_factory=list)
    latency: list[float] = field(default_factory=list)
    tok_per_s: list[float] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        acc, lo, hi = bootstrap_ci(self.correct)
        by_cat = defaultdict(list)
        for c, ok in zip(self.categories, self.correct, strict=True):
            by_cat[c].append(ok)
        q = lambda xs, p: float(np.percentile(xs, p)) if xs else float("nan")  # noqa: E731
        return {"model": self.model, "n": len(self.correct), "accuracy": acc, "ci": [lo, hi],
                "by_category": {c: float(np.mean(v)) for c, v in sorted(by_cat.items())},
                "ttft_p50_ms": q(self.ttft, 50) * 1e3, "ttft_p95_ms": q(self.ttft, 95) * 1e3,
                "latency_p50_ms": q(self.latency, 50) * 1e3, "latency_p95_ms": q(self.latency, 95) * 1e3,
                "decode_tok_per_s": q(self.tok_per_s, 50)}


def evaluate_model(client: OpenAIChat, tasks: list[dict], warmup: int = 1) -> ModelResult:
    for t in tasks[:warmup]:  # first request loads the model: keep it out of the latency numbers
        client.complete(t["prompt"])
    res = ModelResult(client.model)
    for t in tasks:
        c = client.complete(t["prompt"])
        res.correct.append(int(score(t, c.text)))
        res.categories.append(t["category"])
        res.ttft.append(c.ttft_s)
        res.latency.append(c.total_s)
        decode = c.total_s - c.ttft_s
        if c.output_tokens > 1 and decode > 0:
            res.tok_per_s.append((c.output_tokens - 1) / decode)
        res.outputs.append(c.text)
    return res


def run(base_url: str, models: list[str], tasks: list[dict] | None = None, api_key: str | None = None) -> dict:
    tasks = tasks or load_tasks()
    results = [evaluate_model(OpenAIChat(base_url, m, api_key), tasks) for m in models]
    out = {"endpoint": base_url, "tasks": len(tasks), "models": [r.summary() for r in results],
           "comparisons": [], "outputs": {r.model: r.outputs for r in results}}
    if len(results) > 1:
        out["comparisons"] = [{**c, "diff_ci": list(c["diff_ci"])} for c in
                              compare_models({r.model: np.asarray(r.correct) for r in results})]
    return out


def to_markdown(rep: dict) -> str:
    cats = sorted({c for m in rep["models"] for c in m["by_category"]})
    lines = [f"## LLM evaluation: {rep['tasks']} tasks via `{rep['endpoint']}`", "",
             "| model | accuracy (95% CI) | TTFT p50 | latency p50 / p95 | decode tok/s |", "|---|---|---|---|---|"]
    for m in rep["models"]:
        lines.append(f"| `{m['model']}` | {m['accuracy']:.2f} ({m['ci'][0]:.2f}–{m['ci'][1]:.2f}) | "
                     f"{m['ttft_p50_ms']:.0f} ms | {m['latency_p50_ms']:.0f} / {m['latency_p95_ms']:.0f} ms | "
                     f"{m['decode_tok_per_s']:.1f} |")
    lines += ["", "| model | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for m in rep["models"]:
        lines.append(f"| `{m['model']}` | " + " | ".join(f"{m['by_category'].get(c, 0):.2f}" for c in cats) + " |")
    if rep["comparisons"]:
        lines += ["", "| comparison | accuracy diff (95% CI) | McNemar p (Holm) | significant |", "|---|---|---|---|"]
        for c in rep["comparisons"]:
            lines.append(f"| `{c['a']}` vs `{c['b']}` | {c['acc_diff']:+.2f} ({c['diff_ci'][0]:+.2f}, "
                         f"{c['diff_ci'][1]:+.2f}) | {c['p_holm']:.3f} | {'yes' if c['significant'] else 'no'} |")
    return "\n".join(lines) + "\n"
