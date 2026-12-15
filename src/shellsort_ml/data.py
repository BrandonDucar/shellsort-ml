"""Synthetic shell-feature dataset.

HONESTY NOTE: this data is SYNTHETIC. It is generated in code from
class-conditional Gaussian distributions whose parameters are plausible
shell measurements, chosen by hand. It is NOT measured from real shells,
and accuracy on it says nothing about accuracy on real shells. See
DATASET_CARD.md. The point of this repo is a complete, reproducible
training/evaluation/export pipeline with classifiers written from
scratch; swapping in measured features only requires replacing
``generate_dataset`` with a loader that returns the same shapes.
"""
from __future__ import annotations
import numpy as np

CLASS_NAMES = ["conch", "scallop", "clam", "whelk"]
FEATURE_NAMES = [
    "length_mm", "width_mm", "height_mm", "mass_g",
    "spiral_turns", "ridge_count", "aperture_ratio", "hue_degrees",
]
# Hand-chosen class means / stds per feature (plausible, not measured).
_MEANS = np.array([
    [180.0, 110.0, 95.0, 320.0, 6.0, 18.0, 0.55, 35.0],   # conch
    [95.0, 100.0, 28.0, 45.0, 0.0, 42.0, 0.05, 25.0],     # scallop
    [70.0, 85.0, 38.0, 60.0, 0.0, 12.0, 0.03, 45.0],      # clam
    [90.0, 55.0, 50.0, 80.0, 5.0, 22.0, 0.40, 40.0],      # whelk
])
# Standard deviations are deliberately wide so classes overlap: a dataset
# every model scores 100% on would prove nothing. Seed-42 test accuracy
# lands around 0.93-0.95 depending on the model.
_STDS = np.array([
    [50.0, 30.0, 24.0, 140.0, 1.6, 10.0, 0.16, 24.0],
    [28.0, 30.0, 12.0, 28.0, 0.6, 16.0, 0.04, 28.0],
    [24.0, 28.0, 16.0, 36.0, 0.6, 8.0, 0.04, 30.0],
    [32.0, 20.0, 18.0, 44.0, 1.8, 12.0, 0.14, 26.0],
])
# Features that cannot be negative / are bounded; clipped after sampling.
_LOWER = np.array([5.0, 5.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])
_UPPER = np.array([400.0, 300.0, 250.0, 900.0, 12.0, 90.0, 0.95, 360.0])

def generate_dataset(n_per_class: int = 300, seed: int = 42):
    """Return (X float64 [n,8], y int64 [n]) — deterministic for a seed."""
    if n_per_class < 10:
        raise ValueError("n_per_class must be >= 10")
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(len(CLASS_NAMES)):
        x = rng.normal(_MEANS[c], _STDS[c], size=(n_per_class, len(FEATURE_NAMES)))
        xs.append(np.clip(x, _LOWER, _UPPER))
        ys.append(np.full(n_per_class, c, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)

def stratified_split(X, y, test_fraction: float = 0.25, seed: int = 42):
    """Seeded stratified split: each class keeps its proportion in both sets."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        idx = idx[rng.permutation(len(idx))]
        n_test = max(1, int(round(len(idx) * test_fraction)))
        test_idx.extend(idx[:n_test]); train_idx.extend(idx[n_test:])
    train_idx = np.array(sorted(train_idx)); test_idx = np.array(sorted(test_idx))
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

class StandardScaler:
    """Mean/std standardisation fitted on training data only."""
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0); self.scale_[self.scale_ == 0] = 1.0
        return self
    def transform(self, X):
        return (X - self.mean_) / self.scale_
    def fit_transform(self, X):
        return self.fit(X).transform(X)
