"""Markdown benchmark report."""
from __future__ import annotations

from .runner import leaderboard


def to_markdown(run: dict) -> str:
    lb = leaderboard(run)
    env = run["env"]
    out = [f"# Model Benchmark Report - run `{run['run_id']}`",
           f"_{run['timestamp']} · Python {env['python']} · {env['machine']} · numpy {env['numpy']}_", "",
           "## Leaderboard (mean over datasets)",
           "Score = 0.6·accuracy + 0.2·latency + 0.2·robustness (min-max normalised)", "",
           "| Rank | Model | Score | Accuracy | p95 latency (bs=1) | Acc @ 0.3σ noise | Size |",
           "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(lb, 1):
        out.append(f"| {i} | **{r['model']}** | {r['score']:.3f} | {r['accuracy']:.4f} | "
                   f"{r['p95_ms']:.2f} ms | {r['robust_acc']:.4f} | {r['size_kb']:.0f} KB |")
    out += ["", "## Per-dataset detail",
            "| Dataset | Model | Acc | F1 | ECE | p50 ms | Throughput bs=32 (samples/s) | Train s | Peak train MB |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in run["records"]:
        m = r["metrics"]
        out.append(f"| {r['dataset']} | {r['model']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                   f"{m.get('ece', float('nan')):.3f} | {m['p50_ms@bs1']:.2f} | {m['throughput_sps@bs32']:,.0f} | "
                   f"{m.get('train_s', 0):.2f} | {m.get('train_peak_mb', 0):.1f} |")
    return "\n".join(out) + "\n"
