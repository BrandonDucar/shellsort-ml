"""Three classifiers written from scratch with NumPy (no sklearn).

- SoftmaxRegression: multinomial logistic regression, full-batch gradient
  descent with L2 regularisation and a numerically stable softmax.
- CentroidClassifier: nearest class mean (Euclidean, standardised space).
- KNNClassifier: k-nearest neighbours with deterministic tie-breaking.
All expose fit(X, y) / predict(X); softmax also predict_proba(X).
Inputs are expected already standardised (see data.StandardScaler).
"""
from __future__ import annotations
import numpy as np

def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class SoftmaxRegression:
    def __init__(self, learning_rate=0.1, epochs=500, l2=1e-4, seed=42):
        self.learning_rate, self.epochs, self.l2, self.seed = learning_rate, epochs, l2, seed
    def fit(self, X, y):
        n, d = X.shape; k = int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.arange(k)
        self.W_ = rng.normal(0, 0.01, size=(d, k)); self.b_ = np.zeros(k)
        Y = np.eye(k)[y]; self.loss_history_ = []
        for _ in range(self.epochs):
            P = _softmax(X @ self.W_ + self.b_)
            self.loss_history_.append(float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1)))
                                            + self.l2 * np.sum(self.W_ ** 2)))
            G = (P - Y) / n
            self.W_ -= self.learning_rate * (X.T @ G + 2 * self.l2 * self.W_)
            self.b_ -= self.learning_rate * G.sum(axis=0)
        return self
    def predict_proba(self, X):
        return _softmax(X @ self.W_ + self.b_)
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

class CentroidClassifier:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        return self
    def predict(self, X):
        d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(d, axis=1)]

class KNNClassifier:
    def __init__(self, k=5):
        if k < 1: raise ValueError("k must be >= 1")
        self.k = k
    def fit(self, X, y):
        self.X_, self.y_ = X.copy(), y.copy(); self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        # Squared Euclidean distances, chunked to bound memory.
        out = []
        for start in range(0, len(X), 256):
            chunk = X[start:start + 256]
            d = ((chunk[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
            nn = np.argsort(d, axis=1, kind="stable")[:, :self.k]
            for row in nn:
                votes = np.bincount(self.y_[row], minlength=int(self.classes_.max()) + 1)
                out.append(int(np.argmax(votes)))  # ties -> lowest class index
        return np.array(out)
