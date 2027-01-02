"""LLM evaluation over any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, llama.cpp, LM Studio).

For every task the client *streams* the completion, so it measures what users feel:
* TTFT: time to first token
* end-to-end latency, and output tokens per second (decode speed)
* accuracy per category, with bootstrap 95% CIs, and pairwise McNemar tests between models

The bundled task set (``data/llm_tasks.jsonl``, 40 items) covers arithmetic, word problems,
facts, JSON field extraction and string manipulation, each with a deterministic scorer.

Reasoning models spend output tokens on thinking before they answer. A limit that is fine for a small
model can leave them with a cut-off or empty answer, so the limit is a setting, and the report says how
many answers it cut off. Tokens are recorded as the server reports them, and cost only from prices you give.
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlsplit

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
    input_tokens: int | None = None      # None: the server didn't say
    reasoning_tokens: int | None = None  # part of output_tokens, and paid for like them
    cut_off: bool = False                # the answer reached the token limit
    decode_s: float = 0.0                # from the first token to the last
    decode_tokens: int = 0               # the tokens made in that time


class TokenBudgetReached(RuntimeError):
    """The next request could pass the run's token budget, so it was not sent."""


class TokenBudget:
    """Stops a run before a request could pass ``limit`` tokens. Counts the most each could use until
    the server says what it did use."""

    def __init__(self, limit: int | None):
        self.limit, self.used = limit, 0

    def reserve(self, most: int) -> None:
        if self.limit is not None and self.used + most > self.limit:
            raise TokenBudgetReached(f"the next request could use {most:,} tokens, and {self.used:,} of "
                                     f"{self.limit:,} are used. Nothing more was sent")
        self.used += most


def is_local(base_url: str) -> bool:
    return urlsplit(base_url).hostname in ("localhost", "127.0.0.1", "::1")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would take the key to another address."""

    def redirect_request(self, *args):
        return None


_open = urllib.request.build_opener(_NoRedirect).open


class OpenAIChat:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120,
                 max_tokens: int = 64, reasoning_effort: str | None = None, budget: TokenBudget | None = None,
                 tries: int = 6):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_tokens = model, timeout, max_tokens
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.reasoning_effort, self.budget, self.tries = reasoning_effort, budget or TokenBudget(None), tries

    def _body(self, prompt: str) -> dict:
        body = {"model": self.model, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        if self.reasoning_effort is None:
            return {**body, "max_tokens": self.max_tokens}
        # Reasoning models take this name for the limit, and it covers their hidden thinking too.
        return {**body, "max_completion_tokens": self.max_tokens, "reasoning_effort": self.reasoning_effort}

    def complete(self, prompt: str) -> Completion:
        # A token is at least a byte. 256 covers what the model's own format adds.
        most = len((SYSTEM + prompt).encode()) + 256 + self.max_tokens
        for left in reversed(range(self.tries)):
            self.budget.reserve(most)
            try:
                done = self._ask(json.dumps(self._body(prompt)).encode())
            except urllib.error.HTTPError as e:
                if e.code != 429 or not left:  # only "too many requests" is tried again, and it costs nothing
                    raise
                self.budget.used -= most
                wait = e.headers.get("Retry-After", "")
                time.sleep(min(int(wait), 60) if wait.isdecimal() else 10)
                continue
            if done.input_tokens is not None and not done.tokens_estimated:
                self.budget.used += done.input_tokens + done.output_tokens - most
            return done
        raise AssertionError("unreachable")

    def _ask(self, body: bytes) -> Completion:
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json",
                                                      "Authorization": f"Bearer {self.key}"})
        t0 = time.perf_counter()
        ttft, first, parts, usage, chunks, ended, thought = None, None, [], {}, 0, None, False
        with _open(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage = msg["usage"]
                for ch in msg.get("choices", []):
                    ended = ch.get("finish_reason") or ended
                    delta = ch.get("delta") or {}
                    text, thinking = delta.get("content"), delta.get("reasoning_content") or delta.get("reasoning")
                    if first is None and (text or thinking):
                        first = time.perf_counter() - t0
                    thought = thought or bool(thinking)
                    if text:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(text)
                        chunks += 1
        total = time.perf_counter() - t0
        out = usage.get("completion_tokens")
        # OpenAI's models put it in the details, and gpt-oss-120b in Azure beside them.
        hidden = (usage.get("completion_tokens_details") or usage).get("reasoning_tokens")
        made = out if out is not None else chunks
        # Thinking that wasn't streamed happened before the first token, so it is no part of the decode speed.
        return Completion("".join(parts), ttft if ttft is not None else total, total, made, out is None,
                          usage.get("prompt_tokens"), hidden, ended == "length",
                          total - first if first is not None else 0.0, made if thought else made - (hidden or 0))


# --------------------------------------------------------------- evaluation
MIN_STREAMED = 0.01  # the share of a request spent receiving the answer, below which it came in one piece


@dataclass
class ModelResult:
    model: str
    correct: list[int] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    ttft: list[float] = field(default_factory=list)
    latency: list[float] = field(default_factory=list)
    tok_per_s: list[float] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    input_tokens: list[int | None] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    reasoning_tokens: list[int | None] = field(default_factory=list)
    cut_off: int = 0
    estimated: bool = False

    def _tokens_and_cost(self, price: tuple[float, float] | None) -> dict:
        """What the scored answers used. Cost is None unless the server counted every token."""
        known = None not in self.input_tokens
        sent = sum(self.input_tokens) if known else None
        cost = None
        if price and known and not self.estimated:
            cost = (sent * price[0] + sum(self.output_tokens) * price[1]) / 1e6
        right = sum(self.correct)
        return {"input_tokens": sent, "output_tokens": sum(self.output_tokens), "tokens_estimated": self.estimated,
                "reasoning_tokens": None if None in self.reasoning_tokens else sum(self.reasoning_tokens),
                "cut_off": self.cut_off, "empty": sum(not o.strip() for o in self.outputs),
                "price_per_million": list(price) if price else None, "cost_usd": cost,
                "cost_per_correct_usd": cost / right if cost is not None and right else None}

    def summary(self, price: tuple[float, float] | None = None) -> dict:
        acc, lo, hi = bootstrap_ci(self.correct)
        by_cat = defaultdict(list)
        for c, ok in zip(self.categories, self.correct, strict=True):
            by_cat[c].append(ok)
        q = lambda xs, p: float(np.percentile(xs, p)) if xs else float("nan")  # noqa: E731
        return {"model": self.model, "n": len(self.correct), "accuracy": acc, "ci": [lo, hi],
                "by_category": {c: float(np.mean(v)) for c, v in sorted(by_cat.items())},
                "ttft_p50_ms": q(self.ttft, 50) * 1e3, "ttft_p95_ms": q(self.ttft, 95) * 1e3,
                "latency_p50_ms": q(self.latency, 50) * 1e3, "latency_p95_ms": q(self.latency, 95) * 1e3,
                "decode_tok_per_s": q(self.tok_per_s, 50) if self.tok_per_s else None, **self._tokens_and_cost(price)}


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
        # A server can hold an answer back and send it in one piece. Then there is no stream to time.
        if c.decode_tokens > 1 and c.decode_s > MIN_STREAMED * c.total_s:
            res.tok_per_s.append((c.decode_tokens - 1) / c.decode_s)
        res.outputs.append(c.text)
        res.input_tokens.append(c.input_tokens)
        res.output_tokens.append(c.output_tokens)
        res.reasoning_tokens.append(c.reasoning_tokens)
        res.cut_off += c.cut_off
        res.estimated = res.estimated or c.tokens_estimated
    return res


def run(base_url: str, models: list[str], tasks: list[dict] | None = None, api_key: str | None = None, *,
        max_tokens: int = 64, reasoning_effort: str | None = None, prices: dict | None = None,
        token_budget: int | None = None, earlier: dict | None = None) -> dict:
    """``prices``: {model: (dollars per million tokens in, out)}. ``earlier``: a report on the same tasks, whose
    models join the comparison."""
    tasks, prices = tasks or load_tasks(), prices or {}
    ids = [t["id"] for t in tasks]
    if earlier is not None:
        if earlier.get("task_ids") != ids:
            raise ValueError("the earlier report has other tasks, so its models can't be compared")
        if set(models) & set(earlier["correct"]):
            raise ValueError("the earlier report already has one of these models")
    budget = TokenBudget(token_budget)
    results = [evaluate_model(OpenAIChat(base_url, m, api_key, max_tokens=max_tokens,
                                         reasoning_effort=reasoning_effort, budget=budget), tasks) for m in models]
    settings = {"endpoint": base_url, "max_tokens": max_tokens, "reasoning_effort": reasoning_effort}
    out = {"endpoint": base_url, "tasks": len(tasks), "task_ids": ids,
           "models": [{**r.summary(prices.get(r.model)), **settings} for r in results],
           "comparisons": [], "outputs": {r.model: r.outputs for r in results},
           "correct": {r.model: r.correct for r in results},
           "tokens_used_with_warmup": budget.used}
    if earlier is not None:
        out["models"] += earlier["models"]
        for name in ("outputs", "correct"):
            out[name].update(earlier[name])
    if len(out["correct"]) > 1:
        out["comparisons"] = [{**c, "diff_ci": list(c["diff_ci"])} for c in
                              compare_models({m: np.asarray(c) for m, c in out["correct"].items()})]
    return out


def to_markdown(rep: dict) -> str:
    cats = sorted({c for m in rep["models"] for c in m["by_category"]})

    def shown(value, form):
        return "n/a" if value is None else format(value, form)

    lines = [f"## LLM evaluation: {rep['tasks']} tasks via `{rep['endpoint']}`", "",
             "| model | accuracy (95% CI) | TTFT p50 | latency p50 / p95 | decode tok/s |", "|---|---|---|---|---|"]
    for m in rep["models"]:
        lines.append(f"| `{m['model']}` | {m['accuracy']:.2f} ({m['ci'][0]:.2f}–{m['ci'][1]:.2f}) | "
                     f"{m['ttft_p50_ms']:.0f} ms | {m['latency_p50_ms']:.0f} / {m['latency_p95_ms']:.0f} ms | "
                     f"{shown(m['decode_tok_per_s'], '.1f')} |")
    lines += ["", "| model | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for m in rep["models"]:
        lines.append(f"| `{m['model']}` | " + " | ".join(f"{m['by_category'].get(c, 0):.2f}" for c in cats) + " |")
    lines += ["", "| model | token limit | tokens in | tokens out (reasoning) | cut off | empty | cost | "
              "cost per correct answer |", "|" + "---|" * 8]
    for m in rep["models"]:
        lines.append(f"| `{m['model']}` | {m['max_tokens']} | {shown(m['input_tokens'], ',')} | "
                     f"{'about ' * m['tokens_estimated']}{m['output_tokens']:,} "
                     f"({shown(m['reasoning_tokens'], ',')}) | "
                     f"{m['cut_off']} | {m['empty']} | {shown(m['cost_usd'], '.5f')} | "
                     f"{shown(m['cost_per_correct_usd'], '.6f')} |")
    lines += ["", "Cost is in US dollars, from the prices given for the run. It leaves out the one warm-up request."]
    for m in rep["models"]:
        if m["cut_off"]:
            lines.append(f"\n**`{m['model']}` reached its limit of {m['max_tokens']} tokens in {m['cut_off']} of "
                         f"{m['n']} answers.** Its accuracy could be higher with a larger limit.")
        if m["decode_tok_per_s"] is None:
            lines.append(f"\n`{m['model']}` has no decode speed: its answers came in one piece, or were too short. "
                         "Its time to first token is then the time to the whole answer.")
    if rep["comparisons"]:
        lines += ["", "| comparison | accuracy diff (95% CI) | McNemar p (Holm) | significant |", "|---|---|---|---|"]
        for c in rep["comparisons"]:
            lines.append(f"| `{c['a']}` vs `{c['b']}` | {c['acc_diff']:+.2f} ({c['diff_ci'][0]:+.2f}, "
                         f"{c['diff_ci'][1]:+.2f}) | {c['p_holm']:.3f} | {'yes' if c['significant'] else 'no'} |")
    return "\n".join(lines) + "\n"
