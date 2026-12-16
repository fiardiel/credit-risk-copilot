import numpy as np

from copilot.stats import bootstrap_auc_diff, bootstrap_auc_diffs

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 500)
RANDOM = rng.random(500)


def test_bootstrap_identical_models_ci_contains_zero():
    mean, lo, hi = bootstrap_auc_diff(Y, RANDOM, RANDOM, n=200)
    assert mean == 0 and lo <= 0 <= hi


def test_bootstrap_better_model_positive():
    perfect = Y.astype(float)  # ranks every defaulter above every payer
    mean, lo, hi = bootstrap_auc_diff(Y, RANDOM, perfect, n=200)
    assert lo > 0 and mean > 0.4


def test_bootstrap_deterministic():
    assert bootstrap_auc_diff(Y, RANDOM, Y * 0.5 + RANDOM * 0.5, n=100, seed=3) == \
           bootstrap_auc_diff(Y, RANDOM, Y * 0.5 + RANDOM * 0.5, n=100, seed=3)


def test_summary_matches_the_draws():
    draws = bootstrap_auc_diffs(Y, RANDOM, Y * 0.5 + RANDOM * 0.5, n=100, seed=3)
    assert len(draws) == 100
    mean, lo, hi = bootstrap_auc_diff(Y, RANDOM, Y * 0.5 + RANDOM * 0.5, n=100, seed=3)
    assert (mean, lo, hi) == (draws.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5))
