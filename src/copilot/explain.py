"""SHAP: split one applicant's risk score into per-column pushes."""

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import shap


@dataclass
class Factor:
    feature: str
    value: float      # the applicant's value for this column
    shap: float       # push on the score (log-odds units); > 0 means more risk
    direction: Literal["up", "down"]


def top_factors(model, X_row: pd.DataFrame, k: int = 5) -> list[Factor]:
    """The k biggest pushes for one applicant (a one-row DataFrame), biggest first."""
    pushes = shap.TreeExplainer(model).shap_values(X_row)[0]
    factors = [Factor(col, float(X_row.iloc[0][col]), float(s), "up" if s > 0 else "down")
               for col, s in zip(X_row.columns, pushes)]
    return sorted(factors, key=lambda f: abs(f.shap), reverse=True)[:k]
