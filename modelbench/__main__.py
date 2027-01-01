"""modelbench CLI.

    python -m modelbench run  --out results/run.json --report results/REPORT.md
    python -m modelbench run  --datasets iris digits --models logreg mlp
    python -m modelbench gate --current results/run.json --baseline results/baseline.json
    python -m modelbench stats --run results/run.json            # which accuracy gaps are significant?
    python -m modelbench onnx --dataset digits                    # sklearn vs ONNX fp32 vs ONNX int8
    python -m modelbench llm --base-url http://localhost:11434/v1 --models qwen2.5:0.5b smollm2:360m
    python -m modelbench llm --help                               # reasoning models, prices, token budget
"""
from __future__ import annotations

import argparse
import os
import sys

from . import runner
from .adapters import default_zoo
from .report import to_markdown


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _price(text: str) -> tuple[str, tuple[float, float]]:
    model, _, rest = text.rpartition("=")
    try:
        into, out = (float(x) for x in rest.split(","))
    except ValueError:
        into = out = -1.0
    if not model or not (0 <= into < 1000 and 0 <= out < 1000):
        raise argparse.ArgumentTypeError("give a price as MODEL=IN,OUT, such as gpt-oss-120b=0.15,0.60")
    return model, (into, out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="modelbench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--datasets", nargs="+", default=runner.DATASETS)
    r.add_argument("--models", nargs="+")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="results/run.json")
    r.add_argument("--report", default="results/REPORT.md")
    g = sub.add_parser("gate")
    g.add_argument("--current", required=True)
    g.add_argument("--baseline", required=True)
    g.add_argument("--max-acc-drop", type=float, default=0.02)
    g.add_argument("--max-latency-ratio", type=float, default=1.5,
                   help="raise on shared CI runners whose timings are noisy")
    st = sub.add_parser("stats")
    st.add_argument("--run", required=True)
    st.add_argument("--datasets", nargs="+")
    o = sub.add_parser("onnx")
    o.add_argument("--dataset", default="digits")
    o.add_argument("--models", nargs="+", default=["logreg", "mlp", "random_forest", "grad_boost"])
    o.add_argument("--out")
    lm = sub.add_parser("llm")
    lm.add_argument("--base-url", required=True)
    lm.add_argument("--models", nargs="+", required=True)
    lm.add_argument("--api-key", help="better left out, and set as OPENAI_API_KEY")
    lm.add_argument("--max-tokens", type=_positive, default=64,
                    help="most output tokens for one answer, thinking included (default: 64)")
    lm.add_argument("--reasoning-effort", choices=("low", "medium", "high"), help="for reasoning models only")
    lm.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT", type=_price,
                    help="dollars per million tokens in and out, for the cost per correct answer")
    lm.add_argument("--token-budget", type=_positive, help="stop before the run could use more tokens than this")
    lm.add_argument("--compare-with", metavar="REPORT.json", help="add the models of an earlier run to the comparison")
    lm.add_argument("--allow-remote", action="store_true",
                    help="allow a server that isn't this computer. It may cost money, and needs --token-budget")
    lm.add_argument("--limit", type=int)
    lm.add_argument("--out", default="results/llm.json")
    lm.add_argument("--report", default="results/LLM_REPORT.md")
    a = p.parse_args(argv)

    if a.cmd == "stats":
        run = runner.load(a.run)
        for ds in a.datasets or sorted({r["dataset"] for r in run["records"]}):
            print(f"\n## {ds}\n| A vs B | acc diff (95% CI) | p (Holm) | significant |\n|---|---|---|---|")
            for r in runner.significance(run, ds):
                print(f"| {r['a']} vs {r['b']} | {r['acc_diff']:+.3f} ({r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f})"
                      f" | {r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |")
        return 0
    if a.cmd == "onnx":
        import warnings
        warnings.filterwarnings("ignore")
        from .onnx_backend import compare_formats
        Xtr, Xte, ytr, yte = runner.load_dataset(a.dataset)
        zoo = default_zoo()
        rows = [r for m in a.models for r in compare_formats(zoo[m], Xtr, ytr, Xte, yte)]
        print("| model | format | accuracy | agreement | size | p50 latency (bs=1) | throughput |\n"
              "|---|---|---|---|---|---|---|")
        for r in rows:
            if "error" in r:
                print(f"| {r['model']} | {r['format']} | {r['error']} ||||")
            else:
                print(f"| {r['model']} | {r['format']} | {r['accuracy']:.4f} | {r['agreement']:.2%} | "
                      f"{r['size_kb']:,.1f} KB | {r['p50_ms']:.3f} ms | {r['throughput_sps']:,.0f}/s |")
        if a.out:
            import json
            json.dump(rows, open(a.out, "w"), indent=2)
        return 0
    if a.cmd == "llm":
        import json

        from . import llm_eval
        if not llm_eval.is_local(a.base_url):
            if not a.allow_remote or not a.token_budget:
                p.error("this server isn't on this computer and may cost money. Add --allow-remote and --token-budget")
            if not a.base_url.startswith("https://"):
                p.error("a remote server needs https")
        tasks = llm_eval.load_tasks()[: a.limit] if a.limit else None
        earlier = None
        if a.compare_with:
            with open(a.compare_with) as fh:
                earlier = json.load(fh)
        try:
            rep = llm_eval.run(a.base_url, a.models, tasks, a.api_key, max_tokens=a.max_tokens,
                               reasoning_effort=a.reasoning_effort, prices=dict(a.price),
                               token_budget=a.token_budget, earlier=earlier)
        except (llm_eval.TokenBudgetReached, ValueError) as e:
            print(f"Stopped: {e}", file=sys.stderr)
            return 1
        for path in (a.out, a.report):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=2)
        md = llm_eval.to_markdown(rep)
        open(a.report, "w").write(md)
        print(md)
        return 0

    if a.cmd == "run":
        zoo = default_zoo(a.seed)
        models = {k: zoo[k] for k in a.models} if a.models else zoo
        run = runner.run_suite(models, a.datasets, a.seed)
        for path in (a.out, a.report):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        runner.save(run, a.out)
        md = to_markdown(run)
        open(a.report, "w").write(md)
        print(md)
        return 0
    problems = runner.regression_gate(runner.load(a.current), runner.load(a.baseline),
                                       a.max_acc_drop, a.max_latency_ratio)
    for pr in problems:
        print("REGRESSION:", pr)
    print("gate:", "FAIL" if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
