# AI Model Evaluation & Benchmarking Platform

[![CI](https://github.com/Blessed4rea1/ai-model-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Blessed4rea1/ai-model-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange) ![License](https://img.shields.io/badge/license-MIT-green)

Evaluates models the way production ML teams do. It measures more than accuracy: also
**calibration, tail latency, throughput, memory, model size and robustness to data shift**.
It ranks models on a composite leaderboard and runs a **regression gate in CI**, so a model
that gets worse cannot be merged.

## What it measures
| Dimension | Metrics |
|---|---|
| Quality | Accuracy, macro-F1 |
| Reliability | Expected Calibration Error (ECE); accuracy under 0.1σ / 0.3σ / 0.5σ Gaussian covariate shift |
| Speed | p50 / p95 / p99 latency at batch size 1, throughput at batch size 32 |
| Cost | Peak train and inference memory (tracemalloc), serialised model size, training time |

## Architecture
```
adapters.py   SklearnModel · HTTPModel (any JSON API)  ← uniform fit/predict/predict_proba
metrics.py    quality · ECE · latency percentiles · peak memory · robustness
runner.py     datasets → evaluate() → run JSON (run_id, env) → leaderboard() → regression_gate()
serve.py      expose any model as a REST endpoint (benchmarks network-served models too)
report.py     Markdown leaderboard + per-dataset table
```

## Quick start
```bash
pip install -e .[dev]
python -m modelbench run                                  # 5 models × 5 datasets
python -m modelbench run --models logreg mlp --datasets digits
python -m modelbench gate --current results/run.json --baseline results/baseline.json
python -m modelbench.serve --model random_forest --port 8080   # then benchmark it via HTTPModel
pytest -q
```

## Results (5 models × 5 datasets, CPU)
| Rank | Model | Score | Accuracy | p95 latency | Acc @ 0.3σ noise | Size |
|---|---|---|---|---|---|---|
| 1 | MLP | 0.808 | 0.915 | 0.30 ms | 0.877 | 140 KB |
| 2 | Random Forest | 0.800 | **0.927** | 9.23 ms | **0.886** | 5.2 MB |
| 3 | Gradient Boosting | 0.650 | 0.915 | 0.63 ms | 0.850 | 523 KB |
| 4 | Logistic Regression | 0.491 | 0.898 | **0.23 ms** | 0.858 | **3 KB** |
| 5 | k-NN | 0.210 | 0.879 | 1.06 ms | 0.855 | 273 KB |

**Insight:** Random Forest is the most accurate and the most robust, but its p95 latency is about
30× the MLP's and the model is about 37× larger. Once latency counts, the MLP wins.
Full report: [`results/REPORT.md`](results/REPORT.md).

## MLOps workflow
1. `results/baseline.json` is committed as the reference run.
2. Every push re-runs the suite in GitHub Actions.
3. `modelbench gate` fails the build if any model/dataset loses more than 2 accuracy points
   (or latency regresses past a configurable ratio).
4. The report is uploaded as a build artifact.

## Roadmap
- [ ] PyTorch / ONNX Runtime adapters and quantised-model comparison
- [ ] LLM evaluation (exact-match, latency per token) via OpenAI-compatible endpoints
- [ ] MLflow tracking integration
- [ ] Streamlit dashboard

## License
MIT © Anfal Mohamoud
