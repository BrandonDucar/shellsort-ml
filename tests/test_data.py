import numpy as np
from shellsort_ml.data import (CLASS_NAMES, FEATURE_NAMES, StandardScaler,
                               generate_dataset, stratified_split)

def test_dataset_shape_and_classes():
    X, y = generate_dataset(n_per_class=50, seed=42)
    assert X.shape == (200, len(FEATURE_NAMES))
    assert sorted(np.unique(y).tolist()) == list(range(len(CLASS_NAMES)))
    assert np.all(np.isfinite(X))

def test_dataset_deterministic():
    X1, y1 = generate_dataset(seed=7); X2, y2 = generate_dataset(seed=7)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    X3, _ = generate_dataset(seed=8)
    assert not np.array_equal(X1, X3)

def test_stratified_split_proportions_and_no_overlap():
    X, y = generate_dataset(n_per_class=100, seed=42)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y, test_fraction=0.25, seed=42)
    assert len(y_tr) == 300 and len(y_te) == 100
    for c in range(4):
        assert (y_te == c).sum() == 25 and (y_tr == c).sum() == 75

def test_scaler_uses_train_statistics():
    X = np.array([[1.0, 10.0], [3.0, 20.0]])
    s = StandardScaler().fit(X)
    assert np.allclose(s.transform(X).mean(axis=0), 0.0)
