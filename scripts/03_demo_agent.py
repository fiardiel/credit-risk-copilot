"""Ask Claude (with the risk tool) about one 2013 applicant, using the real Model A.

Usage:
  uv run python scripts/03_demo_agent.py              # no API call: prints example ids (approve / review / decline)
  uv run python scripts/03_demo_agent.py <applicant_id>   # one live Claude call (a fraction of a cent)
"""

import json
import sys
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from copilot.data import time_split, to_numeric_features
from copilot.explain import top_factors

P = Path("data/processed")
_, test = time_split(pd.read_parquet(P / "loans.parquet"), 2013)
test = test.set_index("id")
X_test = to_numeric_features(test)[json.loads((P / "model_a_features.json").read_text())]
model = XGBClassifier()
model.load_model(P / "model_a.json")


def lookup(applicant_id: str) -> dict:
    """Risk and top-5 SHAP reasons for one applicant. Raises KeyError if the id is not a 2013 applicant."""
    row = X_test.loc[[applicant_id]]
    raw = test.loc[applicant_id]
    return {
        "applicant_id": applicant_id,
        "default_probability": round(float(model.predict_proba(row)[0, 1]), 3),
        "factors": [{"feature": f.feature,
                     "value": raw[f.feature] if f.feature in raw.index else round(f.value, 2),  # "E" beats 5.0
                     "direction": f.direction, "shap": round(f.shap, 3)}
                    for f in top_factors(model, row, k=5)],
    }


if len(sys.argv) < 2:
    p = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    for label, band in [("approve (<10%)", p[p < 0.10]), ("review (10-25%)", p[(p >= 0.10) & (p <= 0.25)]),
                        ("decline (>25%)", p[p > 0.25])]:
        print(f"{label:16} e.g. applicant {band.sample(1, random_state=0).index[0]}")
    sys.exit()

from dotenv import load_dotenv  # only the live path needs the key
import anthropic
from copilot.agent import run_agent

load_dotenv()
applicant_id = sys.argv[1]
result = run_agent(anthropic.Anthropic(), f"Should we approve applicant {applicant_id}? Explain why.", lookup)

print("What the tool returned (the only reasons Claude may use):")
try:
    print(json.dumps(lookup(applicant_id), indent=2, default=str))
except KeyError:
    print(f"  applicant {applicant_id} not found")
print(f"\nTool calls: {result.tool_calls}   rounds: {result.turns}   hit the limit: {result.stopped_by_cap}")
print(f"\nClaude's note:\n{result.text}")
