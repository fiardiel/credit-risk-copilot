"""Is model B really better than model A, or did it get lucky on this test set?"""

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_auc_diffs(y, p_a, p_b, n: int = 1000, seed: int = 0) -> np.ndarray:
    """AUC(B) - AUC(A) on each of n redrawn test sets.

    Paired: each redraw picks the same loans for both models, so only the models differ, not the luck of the draw.
    """
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))  # draw len(y) loans with replacement
        if y[idx].min() == y[idx].max():  # a draw with only one class has no AUC
            continue
        diffs.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    return np.array(diffs)


def bootstrap_auc_diff(y, p_a, p_b, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(mean gain, 2.5th percentile, 97.5th percentile) of bootstrap_auc_diffs: the middle 95% range."""
    diffs = bootstrap_auc_diffs(y, p_a, p_b, n, seed)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)
