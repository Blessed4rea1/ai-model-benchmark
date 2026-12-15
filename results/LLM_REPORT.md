## LLM evaluation: 40 tasks via Ollama on a GitHub Actions runner (2 vCPU)

| model | accuracy (95% CI) | TTFT p50 | latency p50 / p95 | decode tok/s |
|---|---|---|---|---|
| `qwen2.5:0.5b` | 0.75 (0.62–0.88) | 122 ms | 172 / 370 ms | 56.8 |
| `smollm2:360m` | 0.53 (0.38–0.68) | 94 ms | 171 / 410 ms | 48.5 |

| model | arithmetic | capitals | extraction | facts | string | word_problem |
|---|---|---|---|---|---|---|
| `qwen2.5:0.5b` | 0.80 | 0.90 | 1.00 | 1.00 | 0.20 | 0.40 |
| `smollm2:360m` | 0.50 | 0.80 | 0.60 | 0.80 | 0.00 | 0.20 |

| comparison | accuracy diff (95% CI) | McNemar p (Holm) | significant |
|---|---|---|---|
| `qwen2.5:0.5b` vs `smollm2:360m` | +0.23 (+0.07, +0.38) | 0.012 | yes |

Source: CI run https://github.com/Blessed4rea1/ai-model-benchmark/actions/runs/49547606118 (job `llm`). Each CI run regenerates this as an artifact.
