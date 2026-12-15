import numpy as np
from shellsort_ml.data import StandardScaler, generate_dataset, stratified_split
from shellsort_ml.models import CentroidClassifier, KNNClassifier, SoftmaxRegression

def _split():
    X, y = generate_dataset(seed=42)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y, seed=42)
    s = StandardScaler().fit(X_tr)
    return s.transform(X_tr), s.transform(X_te), y_tr, y_te

def test_softmax_learns_and_loss_decreases():
    X_tr, X_te, y_tr, y_te = _split()
    m = SoftmaxRegression(seed=42).fit(X_tr, y_tr)
    assert m.loss_history_[-1] < m.loss_history_[0]
    assert (m.predict(X_te) == y_te).mean() > 0.85
    p = m.predict_proba(X_te)
    assert np.allclose(p.sum(axis=1), 1.0)

def test_softmax_deterministic():
    X_tr, _, y_tr, _ = _split()
    a = SoftmaxRegression(seed=42).fit(X_tr, y_tr)
    b = SoftmaxRegression(seed=42).fit(X_tr, y_tr)
    assert np.array_equal(a.W_, b.W_)

def test_centroid_and_knn_reasonable():
    X_tr, X_te, y_tr, y_te = _split()
    for m in (CentroidClassifier(), KNNClassifier(k=5)):
        m.fit(X_tr, y_tr)
        assert (m.predict(X_te) == y_te).mean() > 0.80
