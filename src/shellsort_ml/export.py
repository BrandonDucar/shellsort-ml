"""Model export: documented JSON weights format (v1) with a loader.

Why JSON instead of ONNX: the only runtime dependency is NumPy. Adding
the ONNX toolchain for a single linear layer would make the repo heavier
to reproduce, and a hand-encoded ONNX protobuf that was never validated
by onnxruntime would be a claim we cannot back. The JSON format below is
fully specified, human-readable, and loadable with the standard library.
The softmax model is one affine map + softmax, so it converts trivially
to ONNX (Gemm -> Softmax) if a deployment ever needs it.

Format v1 fields: format, version, model_type, class_names,
feature_names, scaler {mean, scale}, weights [n_features][n_classes],
bias [n_classes], trained_on (provenance string).
"""
from __future__ import annotations
import json
import numpy as np
from .models import _softmax

def export_softmax_json(model, scaler, class_names, feature_names, path, trained_on):
    payload = {
        "format": "shellsort-softmax-json", "version": 1,
        "model_type": "softmax_regression",
        "class_names": list(class_names), "feature_names": list(feature_names),
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "weights": model.W_.tolist(), "bias": model.b_.tolist(),
        "trained_on": trained_on,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload

class JsonSoftmaxModel:
    """Standalone predictor for an exported JSON model (NumPy only)."""
    def __init__(self, payload):
        if payload.get("format") != "shellsort-softmax-json" or payload.get("version") != 1:
            raise ValueError("unsupported model format/version")
        self.class_names = payload["class_names"]
        self.feature_names = payload["feature_names"]
        self.mean_ = np.array(payload["scaler"]["mean"], dtype=float)
        self.scale_ = np.array(payload["scaler"]["scale"], dtype=float)
        self.W_ = np.array(payload["weights"], dtype=float)
        self.b_ = np.array(payload["bias"], dtype=float)
    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))
    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {X.shape[1]}")
        return _softmax(((X - self.mean_) / self.scale_) @ self.W_ + self.b_)
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
