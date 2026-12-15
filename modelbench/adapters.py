"""Model adapters: a uniform ``fit`` / ``predict`` / ``predict_proba`` surface over
local scikit-learn estimators and remote models served behind an HTTP API."""
from __future__ import annotations

import json
import pickle
import urllib.request
from typing import Dict, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ModelAdapter:
    name: str = "model"

    def fit(self, X, y) -> "ModelAdapter":
        return self

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X) -> Optional[np.ndarray]:
        return None

    def size_bytes(self) -> Optional[int]:
        return None


class SklearnModel(ModelAdapter):
    def __init__(self, name: str, estimator):
        self.name = name
        self.est = estimator

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def predict(self, X):
        return self.est.predict(X)

    def predict_proba(self, X):
        return self.est.predict_proba(X) if hasattr(self.est, "predict_proba") else None

    def size_bytes(self):
        return len(pickle.dumps(self.est))


class HTTPModel(ModelAdapter):
    """Calls a JSON endpoint: POST {"inputs": [[...], ...]} -> {"predictions": [...],
    "probabilities": [[...], ...] (optional)}. Works with ``modelbench.serve``."""

    def __init__(self, name: str, url: str, timeout: float = 10.0):
        self.name, self.url, self.timeout = name, url, timeout

    def _call(self, X) -> dict:
        body = json.dumps({"inputs": np.asarray(X).tolist()}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def predict(self, X):
        return np.asarray(self._call(X)["predictions"])

    def predict_proba(self, X):
        p = self._call(X).get("probabilities")
        return None if p is None else np.asarray(p)


def default_zoo(seed: int = 0) -> Dict[str, ModelAdapter]:
    scaled = lambda est: make_pipeline(StandardScaler(), est)
    return {
        "logreg": SklearnModel("logreg", scaled(LogisticRegression(max_iter=2000))),
        "knn": SklearnModel("knn", scaled(KNeighborsClassifier(5))),
        "random_forest": SklearnModel("random_forest", RandomForestClassifier(200, random_state=seed, n_jobs=1)),
        "grad_boost": SklearnModel("grad_boost", GradientBoostingClassifier(random_state=seed)),
        "mlp": SklearnModel("mlp", scaled(MLPClassifier((64, 32), max_iter=600, random_state=seed))),
    }
