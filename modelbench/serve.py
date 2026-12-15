"""Serve any adapter as a JSON prediction API (stdlib only), so remote/API-hosted
models can be benchmarked exactly like local ones - including network overhead.

    python -m modelbench.serve --model random_forest --dataset iris --port 8080
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .adapters import ModelAdapter, default_zoo


def make_server(model: ModelAdapter, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                X = np.asarray(json.loads(self.rfile.read(n))["inputs"], dtype=float)
                out = {"predictions": model.predict(X).tolist()}
                p = model.predict_proba(X)
                if p is not None:
                    out["probabilities"] = p.tolist()
                body, code = json.dumps(out).encode(), 200
            except Exception as exc:  # report bad input as 400, never crash the server
                body, code = json.dumps({"error": str(exc)}).encode(), 400
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def serve_in_background(model: ModelAdapter) -> tuple[ThreadingHTTPServer, str]:
    srv = make_server(model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/predict"


if __name__ == "__main__":
    from .runner import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="random_forest")
    ap.add_argument("--dataset", default="iris")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    Xtr, _, ytr, _ = load_dataset(a.dataset)
    m = default_zoo()[a.model].fit(Xtr, ytr)
    print(f"serving {a.model} trained on {a.dataset} at http://127.0.0.1:{a.port}/predict")
    make_server(m, port=a.port).serve_forever()
