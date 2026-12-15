"""Deployment formats: export scikit-learn models to ONNX, serve them with ONNX Runtime,
and quantise them to int8. This answers what you gain or lose by shipping the model this way.

* ``to_onnx``      skl2onnx conversion of a fitted pipeline
* ``ONNXModel``    ModelAdapter backed by an onnxruntime InferenceSession (CPU)
* ``quantize``     dynamic int8 quantisation of weights (MatMul/Gemm), in place of float32
* ``compare_formats`` accuracy, prediction agreement, size and latency: sklearn vs ONNX fp32 vs ONNX int8

Requires the ``onnx`` extra: ``pip install modelbench[onnx]``.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from . import metrics
from .adapters import ModelAdapter, SklearnModel


def to_onnx(model: SklearnModel, n_features: int) -> bytes:
    from skl2onnx import to_onnx as _convert
    sample = np.zeros((1, n_features), dtype=np.float32)
    # zipmap=False returns probabilities as a plain tensor instead of a list of dicts
    onx = _convert(model.est, sample, target_opset=17, options={id(model.est): {"zipmap": False}}
                   if hasattr(model.est, "predict_proba") else None)
    return onx.SerializeToString()


class ONNXModel(ModelAdapter):
    def __init__(self, name: str, onnx_bytes: bytes, threads: int = 1):
        import onnxruntime as ort
        self.name = name
        self._bytes = onnx_bytes
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
        self._input = self.sess.get_inputs()[0].name
        self._outputs = [o.name for o in self.sess.get_outputs()]

    def _run(self, X):
        return self.sess.run(None, {self._input: np.asarray(X, dtype=np.float32)})

    def predict(self, X):
        return np.asarray(self._run(X)[0]).ravel()

    def predict_proba(self, X):
        out = self._run(X)
        return np.asarray(out[1]) if len(out) > 1 else None

    def size_bytes(self):
        return len(self._bytes)


def has_quantizable_ops(onnx_bytes: bytes) -> bool:
    import onnx
    graph = onnx.load_from_string(onnx_bytes).graph
    return any(n.op_type in ("MatMul", "Gemm", "Conv") for n in graph.node)


def quantize(onnx_bytes: bytes) -> bytes:
    """Dynamic int8 weight quantisation (activations stay float, scales computed at run time)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "m.onnx"), os.path.join(d, "m.int8.onnx")
        with open(src, "wb") as fh:
            fh.write(onnx_bytes)
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
        with open(dst, "rb") as fh:
            return fh.read()


def compare_formats(model: SklearnModel, Xtr, ytr, Xte, yte, batch_size: int = 1) -> list[dict]:
    """Fit once, then measure the same model in three deployment formats."""
    model.fit(Xtr, ytr)
    fp32 = to_onnx(model, Xtr.shape[1])
    variants: list[tuple[str, ModelAdapter]] = [("sklearn", model), ("onnx-fp32", ONNXModel(model.name, fp32))]
    int8_error = ""
    if has_quantizable_ops(fp32):
        variants.append(("onnx-int8", ONNXModel(model.name, quantize(fp32))))
    else:
        variants.append(("onnx-int8", None))
        int8_error = "n/a: graph uses only ai.onnx.ml operators (no MatMul/Gemm weights to quantise)"
    ref = np.asarray(model.predict(Xte))
    Xte32 = np.asarray(Xte, dtype=np.float32)
    rows = []
    for fmt, m in variants:
        if m is None:
            rows.append({"model": model.name, "format": fmt, "error": int8_error})
            continue
        pred = np.asarray(m.predict(Xte32 if fmt != "sklearn" else Xte))
        lat = metrics.latency(m.predict, Xte32 if fmt != "sklearn" else Xte, batch_size=batch_size)
        rows.append({"model": model.name, "format": fmt,
                     "accuracy": float((pred == yte).mean()),
                     "agreement": float((pred == ref).mean()),
                     "size_kb": (m.size_bytes() or 0) / 1024,
                     "p50_ms": lat["p50_ms"], "p95_ms": lat["p95_ms"],
                     "throughput_sps": lat["throughput_sps"]})
    return rows
