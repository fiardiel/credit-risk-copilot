import numpy as np
import pandas as pd

from copilot.explain import top_factors
from copilot.model import train_model


def test_top_factors_sorted_and_signed():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1000, 4)), columns=["driver", "noise1", "noise2", "noise3"])
    y = pd.Series((X["driver"] + rng.normal(scale=0.3, size=1000) > 0).astype(int))
    model = train_model(X, y)

    row = X.iloc[[0]].assign(driver=3.0)  # a high "driver" value should push risk up
    factors = top_factors(model, row, k=3)

    assert len(factors) == 3
    assert factors[0].feature == "driver" and factors[0].direction == "up"
    sizes = [abs(f.shap) for f in factors]
    assert sizes == sorted(sizes, reverse=True)
    assert all((f.shap > 0) == (f.direction == "up") for f in factors)
