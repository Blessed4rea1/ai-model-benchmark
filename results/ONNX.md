# Deployment formats on digits (CPU, 1 thread, batch size 1)

| model | format | accuracy | agreement | size | p50 latency (bs=1) | throughput |
|---|---|---|---|---|---|---|
| logreg | sklearn | 0.9689 | 100.00% | 7.7 KB | 0.218 ms | 4,546/s |
| logreg | onnx-fp32 | 0.9689 | 100.00% | 4.3 KB | 0.008 ms | 105,734/s |
| logreg | onnx-int8 | n/a: graph uses only ai.onnx.ml operators (no MatMul/Gemm weights to quantise) ||||
| mlp | sklearn | 0.9644 | 100.00% | 216.8 KB | 0.199 ms | 4,756/s |
| mlp | onnx-fp32 | 0.9644 | 100.00% | 27.6 KB | 0.009 ms | 101,923/s |
| mlp | onnx-int8 | 0.9644 | 99.56% | 11.0 KB | 0.011 ms | 85,791/s |
| random_forest | sklearn | 0.9867 | 100.00% | 9,291.6 KB | 7.062 ms | 127/s |
| random_forest | onnx-fp32 | 0.9867 | 100.00% | 5,932.3 KB | 0.033 ms | 28,169/s |
| random_forest | onnx-int8 | n/a: graph uses only ai.onnx.ml operators (no MatMul/Gemm weights to quantise) ||||
| grad_boost | sklearn | 0.9644 | 100.00% | 1,269.0 KB | 0.761 ms | 1,149/s |
| grad_boost | onnx-fp32 | 0.9644 | 100.00% | 548.1 KB | 0.045 ms | 20,119/s |
| grad_boost | onnx-int8 | n/a: graph uses only ai.onnx.ml operators (no MatMul/Gemm weights to quantise) ||||
