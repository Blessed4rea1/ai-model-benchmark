# AI Model Evaluation & Benchmarking Platform

[![CI](https://github.com/Blessed4rea1/ai-model-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Blessed4rea1/ai-model-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![ONNX](https://img.shields.io/badge/ONNX%20Runtime-fp32%20%7C%20int8-005CED) ![LLM](https://img.shields.io/badge/LLM-OpenAI--compatible%20%7C%20Ollama-purple) ![Coverage](https://img.shields.io/badge/coverage-%E2%89%A585%25-brightgreen) ![License](https://img.shields.io/badge/license-MIT-green)

Evaluates models the way production ML teams do. It measures quality **with uncertainty**,
calibration, tail latency, memory, size and robustness to data shift. It tests whether accuracy
gaps are **statistically real**, measures **deployment formats** (ONNX Runtime, int8), and
evaluates **LLMs** over any OpenAI-compatible endpoint. CI runs real open models in CI on every push.

## 1. Are the gaps real? (paired significance testing)
Every record keeps per-example correctness, so models are compared on the **same** test
examples: an exact **McNemar test**, a **paired-bootstrap CI** on the accuracy difference, and
**Holm-Bonferroni** correction across all pairs.

| dataset | pairs significant after Holm correction | example |
|---|---|---|
| digits (450 test images) | **0 / 10** | Random Forest "beats" MLP by 2.2 pts: raw p = 0.02, Holm p = 0.21, **noise** |
| breast_cancer (143) | **0 / 10** | every model is within ±1.4 pts |
| synthetic_hard (750) | **8 / 10** | Random Forest > MLP by 9.3 pts (CI +5.9 to +12.7), **real** |

A leaderboard alone would crown a winner on digits; the statistics say you can't. The **CI
regression gate** applies the same idea: it fails a PR only when accuracy drops by more than
the tolerance **and** the new run's 95% CI excludes the baseline, so noise doesn't block merges.
→ [`results/SIGNIFICANCE.md`](results/SIGNIFICANCE.md)

## 2. Deployment formats: scikit-learn vs ONNX Runtime vs int8
digits, CPU, 1 thread, batch size 1 ([`results/ONNX.md`](results/ONNX.md)):

| model | format | accuracy | agreement with sklearn | size | p50 latency |
|---|---|---|---|---|---|
| Random Forest | sklearn | 0.9867 | 100% | 9.3 MB | 7.06 ms |
| Random Forest | **ONNX fp32** | 0.9867 | 100% | 5.9 MB | **0.033 ms (≈210×)** |
| MLP | sklearn | 0.9644 | 100% | 217 KB | 0.20 ms |
| MLP | ONNX fp32 | 0.9644 | 100% | 28 KB | 0.009 ms |
| MLP | **ONNX int8** | 0.9644 | 99.6% | **11 KB (2.5× smaller)** | 0.011 ms |
| Gradient Boosting | ONNX fp32 | 0.9644 | 100% | 548 KB | 0.045 ms (17×) |

- **fp32 export is prediction-identical** across all models, and CI enforces this.
- **Int8** shrinks the MLP 2.5× without losing accuracy (2 of 450 predictions change). On a model
  this small it doesn't speed things up, because dynamic quantisation adds overhead that only pays off on larger matrices.
- Tree and linear models compile to `ai.onnx.ml` operators that have no weights to quantise. The
  tool reports this as *n/a* with the reason rather than failing.

## 3. LLM evaluation (real models, run in CI)
`python -m modelbench llm` streams completions from any OpenAI-compatible server (OpenAI, Ollama,
vLLM, llama.cpp) and measures **time to first token**, end-to-end latency and **decode tokens/s**.
It scores a 40-task suite (arithmetic, word problems, facts, JSON extraction, string manipulation)
with deterministic scorers, and reports accuracy with bootstrap CIs plus a McNemar test between models.

CI installs **Ollama** and evaluates two open models on a standard 2-vCPU GitHub runner:

| model | accuracy (95% CI) | TTFT p50 | latency p50 / p95 | decode tok/s |
|---|---|---|---|---|
| `qwen2.5:0.5b` | **0.75** (0.62–0.88) | 122 ms | 172 / 370 ms | 56.8 |
| `smollm2:360m` | 0.53 (0.38–0.68) | 94 ms | 171 / 410 ms | 48.5 |

| model | arithmetic | capitals | extraction | facts | string | word problems |
|---|---|---|---|---|---|---|
| `qwen2.5:0.5b` | 0.80 | 0.90 | 1.00 | 1.00 | **0.20** | 0.40 |
| `smollm2:360m` | 0.50 | 0.80 | 0.60 | 0.80 | **0.00** | 0.20 |

Qwen is better by +0.23 (CI +0.07 to +0.38, Holm p = 0.012). The gap is significant even on 40 items.
Both models fail on **reversing and counting characters**. This is the expected tokenizer blind spot: models see sub-word tokens, not letters.

### gpt-oss-120b in Azure against the two small models
One approved run on 2 January 2027, on the same 40 tasks:

| model | accuracy | cost | cost per correct answer |
|---|---|---|---|
| `gpt-oss-120b` | **40 of 40** | $0.0011 | $0.00003 |
| `qwen2.5:0.5b` | 30 of 40 | runs locally | |
| `smollm2:360m` | 21 of 40 | runs locally | |

It beats both small models (Holm p = 0.004 against Qwen). A perfect score also means these tasks are too easy to
compare it with other strong models. [Full report and limits](results/CLOUD_LLM_REPORT.md).

### Reasoning models
A reasoning model thinks before it answers, and the thinking counts as output. The default limit of 64 tokens
suits the two small models above, but can leave a reasoning model with no answer at all. So the limit is a
setting, and the report counts the answers it cut off.

```bash
python -m modelbench llm --base-url https://RESOURCE.openai.azure.com/openai/v1 --models gpt-oss-120b \
  --allow-remote --token-budget 60000 --max-tokens 1024 --reasoning-effort low \
  --price gpt-oss-120b=0.15,0.60 --compare-with results/llm.json
```

- **Tokens** in, out and spent on thinking are recorded as the server reports them
- **Cost per correct answer** comes only from the prices you give. Without them, or without the server's own count, it says *n/a*
- **`--compare-with`** adds the models of an earlier run on the same tasks to the same McNemar and Holm tests
- **A server that isn't this computer** needs `--allow-remote` and `--token-budget`. The run stops before it could pass the budget
- **Different limits aren't a like-for-like test.** The report shows each model's limit, and its speed depends on where it runs

## 4. Classic benchmark suite (5 models × 5 datasets)
| dimension | metrics |
|---|---|
| quality | accuracy **with 95% bootstrap CI**, macro-F1 |
| reliability | Expected Calibration Error; accuracy under 0.1/0.3/0.5σ Gaussian covariate shift |
| speed | p50 / p95 / p99 latency (bs=1), throughput (bs=32) |
| cost | peak train and inference memory (tracemalloc), model size, training time |

Composite leaderboard and per-dataset tables: [`results/REPORT.md`](results/REPORT.md).

## Quick start
```bash
pip install -e .[dev,onnx]
python -m modelbench run                                   # 5 models × 5 datasets → results/
python -m modelbench stats --run results/run.json          # significance tables
python -m modelbench onnx --dataset digits                 # deployment formats
python -m modelbench gate --current results/run.json --baseline results/baseline.json
ollama pull qwen2.5:0.5b && python -m modelbench llm --base-url http://localhost:11434/v1 --models qwen2.5:0.5b
python -m modelbench.serve --model random_forest --port 8080   # benchmark a model behind an HTTP API
pytest -q
```

## CI
| job | proves |
|---|---|
| `test` | ruff, 59 tests, coverage gate ≥ 85% (~97%), Python 3.10 + 3.12 |
| `benchmark-gate` | full suite + **statistical** regression gate against the committed baseline |
| `onnx` | export + ONNX Runtime + int8; fp32 must agree 100% with scikit-learn |
| `llm` | installs Ollama, evaluates two real open models, publishes the report |

[`cloud-benchmark.yml`](.github/workflows/cloud-benchmark.yml) is separate. It compares those two with gpt-oss-120b in Azure, costs money, and runs only when started by hand on `main` and then approved. It has run once; see [the results](results/CLOUD_LLM_REPORT.md).

## Architecture
```
adapters.py      SklearnModel · HTTPModel  (uniform fit / predict / predict_proba)
metrics.py       quality · ECE · latency percentiles · peak memory · robustness
stats.py         bootstrap CI · exact McNemar · paired bootstrap · Holm · repeated splits
runner.py        datasets → evaluate → run JSON (per-example outcomes) → leaderboard / significance / gate
onnx_backend.py  skl2onnx export · ONNX Runtime adapter · dynamic int8 quantisation · format comparison
llm_eval.py      streaming OpenAI-compatible client (TTFT, tok/s) · 40-task suite · scorers · comparisons
serve.py         expose any model as a JSON prediction API
```

## Roadmap
- [ ] PyTorch / Hugging Face adapters and static (calibrated) quantisation
- [ ] LLM-as-judge scoring for open-ended tasks, with agreement against human labels
- [ ] MLflow tracking integration
- [ ] GPU runner benchmarks (CUDA / TensorRT execution providers)

## License
MIT © Abdiqafar Mohamoud
