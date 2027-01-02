## LLM evaluation: 40 tasks via `https://model-dcjjrkdxkkdtq.openai.azure.com/openai/v1`

| model | accuracy (95% CI) | TTFT p50 | latency p50 / p95 | decode tok/s |
|---|---|---|---|---|
| `gpt-oss-120b` | 1.00 (1.00–1.00) ² | 727 ms | 727 / 777 ms | n/a ¹ |
| `qwen2.5:0.5b` | 0.75 (0.62–0.88) | 71 ms | 112 / 265 ms | 67.5 |
| `smollm2:360m` | 0.53 (0.38–0.68) | 52 ms | 116 / 318 ms | 58.2 |

| model | arithmetic | capitals | extraction | facts | string | word_problem |
|---|---|---|---|---|---|---|
| `gpt-oss-120b` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `qwen2.5:0.5b` | 0.80 | 0.90 | 1.00 | 1.00 | 0.20 | 0.40 |
| `smollm2:360m` | 0.50 | 0.80 | 0.60 | 0.80 | 0.00 | 0.20 |

| model | token limit | tokens in | tokens out (reasoning) | cut off | empty | cost | cost per correct answer |
|---|---|---|---|---|---|---|---|
| `gpt-oss-120b` | 1024 | 4,213 | 775 (n/a ³) | 0 | 0 | 0.00110 | 0.000027 |
| `qwen2.5:0.5b` | 64 | 1,811 | 191 (n/a) | 0 | 0 | n/a | n/a |
| `smollm2:360m` | 64 | 1,907 | 265 (n/a) | 0 | 0 | n/a | n/a |

Cost is in US dollars, from the prices given for the run. It leaves out the one warm-up request.

| comparison | accuracy diff (95% CI) | McNemar p (Holm) | significant |
|---|---|---|---|
| `gpt-oss-120b` vs `smollm2:360m` | +0.47 (+0.33, +0.62) | 0.000 | yes |
| `gpt-oss-120b` vs `qwen2.5:0.5b` | +0.25 (+0.12, +0.38) | 0.004 | yes |
| `qwen2.5:0.5b` vs `smollm2:360m` | +0.23 (+0.07, +0.38) | 0.012 | yes |

¹ The run printed 76809.6, which is not a real speed. Azure sent each answer in one piece, so there was no stream to
time, and the time to first token is the time to the whole answer. The tool now prints n/a in this case.

² A bootstrap can't show doubt when every answer is right. The exact 95% interval for 40 of 40 is 0.91–1.00.

³ The tool missed this count, because Azure puts it in another place for this model. That is fixed for later runs.

**What this doesn't show**
- The tasks are short and easy for this model. It got all of them right, so they can't tell it apart from another strong model.
- The speeds aren't comparable. gpt-oss-120b ran in Azure and was timed over the internet. The small models ran on the
  CI machine's own processor.
- It is one run of 40 questions.

Source: run https://github.com/Blessed4rea1/ai-model-benchmark/actions/runs/53230284386 on 2 January 2027, model version 1,
Germany West Central resource with a GlobalStandard deployment, so Azure may process requests in other regions.
