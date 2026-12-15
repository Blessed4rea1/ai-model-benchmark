# Model Benchmark Report - run `27c55e29`
_2026-12-15T09:14:16 · Python 3.13.18 · x86_64 · numpy 2.5.3_

## Leaderboard (mean over datasets)
Score = 0.6·accuracy + 0.2·latency + 0.2·robustness (min-max normalised)

| Rank | Model | Score | Accuracy | p95 latency (bs=1) | Acc @ 0.3σ noise | Size |
|---|---|---|---|---|---|---|
| 1 | **mlp** | 0.808 | 0.9154 | 0.30 ms | 0.8766 | 140 KB |
| 2 | **random_forest** | 0.800 | 0.9266 | 9.23 ms | 0.8857 | 5288 KB |
| 3 | **grad_boost** | 0.650 | 0.9153 | 0.63 ms | 0.8495 | 523 KB |
| 4 | **logreg** | 0.491 | 0.8983 | 0.23 ms | 0.8579 | 3 KB |
| 5 | **knn** | 0.210 | 0.8788 | 1.06 ms | 0.8547 | 273 KB |

## Per-dataset detail
| Dataset | Model | Acc | F1 | ECE | p50 ms | Throughput bs=32 (samples/s) | Train s | Peak train MB |
|---|---|---|---|---|---|---|---|---|
| iris | logreg | 0.9737 | 0.9732 | 0.130 | 0.21 | 104,113 | 0.01 | 0.1 |
| iris | knn | 0.9737 | 0.9732 | 0.037 | 0.77 | 22,954 | 0.00 | 0.0 |
| iris | random_forest | 0.9474 | 0.9459 | 0.049 | 9.43 | 1,984 | 1.22 | 0.3 |
| iris | grad_boost | 0.9737 | 0.9732 | 0.026 | 0.42 | 33,296 | 0.56 | 0.2 |
| iris | mlp | 1.0000 | 1.0000 | 0.024 | 0.24 | 73,633 | 0.28 | 0.4 |
| wine | logreg | 1.0000 | 1.0000 | 0.031 | 0.18 | 116,787 | 0.01 | 0.1 |
| wine | knn | 0.9333 | 0.9333 | 0.040 | 1.02 | 1,525 | 0.00 | 0.0 |
| wine | random_forest | 1.0000 | 1.0000 | 0.104 | 6.63 | 3,318 | 1.07 | 0.3 |
| wine | grad_boost | 0.9778 | 0.9765 | 0.014 | 0.41 | 45,639 | 0.51 | 0.2 |
| wine | mlp | 1.0000 | 1.0000 | 0.016 | 0.22 | 69,135 | 0.17 | 0.5 |
| breast_cancer | logreg | 0.9580 | 0.9550 | 0.008 | 0.19 | 134,551 | 0.01 | 0.2 |
| breast_cancer | knn | 0.9510 | 0.9464 | 0.021 | 0.33 | 53,499 | 0.00 | 0.2 |
| breast_cancer | random_forest | 0.9441 | 0.9400 | 0.028 | 6.77 | 3,913 | 1.19 | 0.4 |
| breast_cancer | grad_boost | 0.9580 | 0.9554 | 0.051 | 0.14 | 169,717 | 0.36 | 0.1 |
| breast_cancer | mlp | 0.9510 | 0.9473 | 0.033 | 0.18 | 134,641 | 0.41 | 0.7 |
| digits | logreg | 0.9689 | 0.9691 | 0.014 | 0.16 | 168,993 | 0.03 | 1.2 |
| digits | knn | 0.9733 | 0.9732 | 0.029 | 0.35 | 51,606 | 0.00 | 0.8 |
| digits | random_forest | 0.9867 | 0.9866 | 0.221 | 6.81 | 3,323 | 1.32 | 0.7 |
| digits | grad_boost | 0.9644 | 0.9647 | 0.021 | 0.81 | 22,041 | 5.61 | 1.1 |
| digits | mlp | 0.9644 | 0.9644 | 0.018 | 0.26 | 113,408 | 0.87 | 1.5 |
| synthetic_hard | logreg | 0.5907 | 0.5897 | 0.054 | 0.16 | 184,169 | 0.02 | 0.8 |
| synthetic_hard | knn | 0.5627 | 0.5600 | 0.036 | 0.53 | 32,971 | 0.00 | 0.7 |
| synthetic_hard | random_forest | 0.7547 | 0.7544 | 0.209 | 6.72 | 3,725 | 2.02 | 0.7 |
| synthetic_hard | grad_boost | 0.7027 | 0.7025 | 0.053 | 0.48 | 40,698 | 5.49 | 0.8 |
| synthetic_hard | mlp | 0.6613 | 0.6609 | 0.276 | 0.21 | 75,816 | 3.80 | 1.2 |
