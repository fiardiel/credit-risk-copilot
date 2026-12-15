import pandas as pd
from sklearn.datasets import make_classification

from copilot.model import evaluate, train_model


def _synthetic(seed=0):
    X, y = make_classification(n_samples=2000, n_features=8, weights=[0.85], random_state=seed)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), pd.Series(y)


def test_train_and_evaluate_on_synthetic():
    X, y = _synthetic()
    model = train_model(X[:1500], y[:1500])
    result = evaluate(model, X[1500:], y[1500:])
    assert set(result) == {"roc_auc", "pr_auc", "brier", "n", "default_rate"}
    assert 0.5 < result["roc_auc"] <= 1 and result["n"] == 500


def test_evaluate_is_deterministic():
    X, y = _synthetic()
    a = evaluate(train_model(X[:1500], y[:1500], seed=0), X[1500:], y[1500:])
    b = evaluate(train_model(X[:1500], y[:1500], seed=0), X[1500:], y[1500:])
    assert a["roc_auc"] == b["roc_auc"]
