# Model Benchmark Report - run `0da1378d`
_2026-12-15T15:08:51 · Python 3.13.18 · x86_64 · numpy 2.5.3_

## Leaderboard (mean over datasets)
Score = 0.6·accuracy + 0.2·latency + 0.2·robustness (min-max normalised)

| Rank | Model | Score | Accuracy | p95 latency (bs=1) | Acc @ 0.3σ noise | Size |
|---|---|---|---|---|---|---|
| 1 | **mlp** | 0.806 | 0.9154 | 0.40 ms | 0.8766 | 140 KB |
| 2 | **random_forest** | 0.800 | 0.9266 | 11.11 ms | 0.8857 | 5288 KB |
| 3 | **grad_boost** | 0.651 | 0.9153 | 0.69 ms | 0.8495 | 523 KB |
| 4 | **logreg** | 0.491 | 0.8983 | 0.26 ms | 0.8579 | 3 KB |
| 5 | **knn** | 0.216 | 0.8788 | 0.96 ms | 0.8547 | 273 KB |

## Per-dataset detail
| Dataset | Model | Acc | F1 | ECE | p50 ms | Throughput bs=32 (samples/s) | Train s | Peak train MB |
|---|---|---|---|---|---|---|---|---|
| iris | logreg | 0.9737 | 0.9732 | 0.130 | 0.16 | 111,444 | 0.01 | 0.1 |
| iris | knn | 0.9737 | 0.9732 | 0.037 | 0.79 | 22,318 | 0.00 | 0.0 |
| iris | random_forest | 0.9474 | 0.9459 | 0.049 | 6.56 | 2,345 | 1.02 | 0.3 |
| iris | grad_boost | 0.9737 | 0.9732 | 0.026 | 0.41 | 39,453 | 0.52 | 0.2 |
| iris | mlp | 1.0000 | 1.0000 | 0.024 | 0.20 | 74,601 | 0.23 | 0.4 |
| wine | logreg | 1.0000 | 1.0000 | 0.031 | 0.20 | 79,820 | 0.01 | 0.1 |
| wine | knn | 0.9333 | 0.9333 | 0.040 | 0.81 | 2,408 | 0.00 | 0.0 |
| wine | random_forest | 1.0000 | 1.0000 | 0.104 | 11.65 | 1,837 | 1.68 | 0.3 |
| wine | grad_boost | 0.9778 | 0.9765 | 0.014 | 0.96 | 20,582 | 0.97 | 0.2 |
| wine | mlp | 1.0000 | 1.0000 | 0.016 | 0.37 | 47,041 | 0.34 | 0.5 |
| breast_cancer | logreg | 0.9580 | 0.9550 | 0.008 | 0.28 | 91,123 | 0.02 | 0.2 |
| breast_cancer | knn | 0.9510 | 0.9464 | 0.021 | 0.70 | 33,433 | 0.01 | 0.2 |
| breast_cancer | random_forest | 0.9441 | 0.9400 | 0.028 | 6.55 | 2,918 | 1.21 | 0.4 |
| breast_cancer | grad_boost | 0.9580 | 0.9554 | 0.051 | 0.13 | 174,623 | 0.34 | 0.1 |
| breast_cancer | mlp | 0.9510 | 0.9473 | 0.033 | 0.17 | 138,420 | 0.45 | 0.7 |
| digits | logreg | 0.9689 | 0.9691 | 0.014 | 0.15 | 153,120 | 0.03 | 1.2 |
| digits | knn | 0.9733 | 0.9732 | 0.029 | 0.48 | 40,424 | 0.00 | 0.8 |
| digits | random_forest | 0.9867 | 0.9866 | 0.221 | 7.08 | 2,121 | 1.38 | 0.7 |
| digits | grad_boost | 0.9644 | 0.9647 | 0.021 | 0.72 | 24,612 | 5.53 | 1.0 |
| digits | mlp | 0.9644 | 0.9644 | 0.018 | 0.22 | 109,470 | 0.86 | 1.5 |
| synthetic_hard | logreg | 0.5907 | 0.5897 | 0.054 | 0.15 | 173,767 | 0.01 | 0.8 |
| synthetic_hard | knn | 0.5627 | 0.5600 | 0.036 | 0.54 | 49,658 | 0.00 | 0.7 |
| synthetic_hard | random_forest | 0.7547 | 0.7544 | 0.209 | 7.97 | 3,888 | 2.02 | 0.7 |
| synthetic_hard | grad_boost | 0.7027 | 0.7025 | 0.053 | 0.51 | 30,550 | 6.58 | 0.8 |
| synthetic_hard | mlp | 0.6613 | 0.6609 | 0.276 | 0.34 | 132,511 | 4.59 | 1.2 |
