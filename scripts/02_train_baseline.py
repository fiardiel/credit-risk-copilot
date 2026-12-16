"""Train Model A (numbers only) on 2007-2012, score it on 2013; write reports/baseline.md.

Usage: uv run python scripts/02_train_baseline.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from copilot.data import time_split, to_numeric_features
from copilot.model import evaluate, train_model

TEST_YEAR = 2013
PROCESSED = Path("data/processed")
REPORT = Path("reports/baseline.md")

df = pd.read_parquet(PROCESSED / "loans.parquet")
train, test = time_split(df, TEST_YEAR)
X_train, X_test = to_numeric_features(train), to_numeric_features(test)

model = train_model(X_train, train["default"])
model.save_model(PROCESSED / "model_a.json")
(PROCESSED / "model_a_features.json").write_text(json.dumps(list(X_train.columns)))

text = test["has_text"]
rows = {"All 2013 loans": evaluate(model, X_test, test["default"]),
        "2013 loans with a note": evaluate(model, X_test[text], test.loc[text, "default"])}
metrics = pd.DataFrame(rows).T[["n", "default_rate", "roc_auc", "pr_auc", "brier"]]
metrics["n"] = metrics["n"].map("{:,.0f}".format)  # text, so the table prints 134,804 not 134804.0000

# Calibration: split 2013 loans into 10 equal groups by predicted risk; compare predicted vs actual.
p = model.predict_proba(X_test)[:, 1]
calib = (pd.DataFrame({"predicted": p, "actual": test["default"].to_numpy()})
         .assign(group=lambda d: pd.qcut(d["predicted"], 10, labels=range(1, 11)))
         .groupby("group", observed=True).agg(n=("actual", "size"), mean_predicted=("predicted", "mean"),
                                              actual_default_rate=("actual", "mean")))

# Catch rate: reject the riskiest X% of 2013 applicants; what share of all defaulters does that catch?
y = test["default"].to_numpy()
caught = np.cumsum(y[np.argsort(-p)]) / y.sum()
shares = [10, 20, 30, 50]
catch = pd.DataFrame({"% rejected (riskiest first)": shares,
                      "% of defaulters caught": [100 * caught[int(s / 100 * len(p)) - 1] for s in shares]})

section = f"""## Model A (numbers only)

Trained on {len(train):,} loans (2007-2012), {X_train.shape[1]} input columns. Settings: `XGB_PARAMS` in
`src/copilot/model.py`, seed 0.

{metrics.to_markdown(floatfmt=".4f", intfmt=",")}

### Calibration (all 2013 loans, 10 equal groups by predicted risk)

{calib.assign(n=calib["n"].map("{:,}".format)).to_markdown(floatfmt=".3f")}

### Catch rate (all 2013 loans)

Reject the riskiest X% of applicants by predicted risk: what share of all defaulters does that catch? Rejecting at
random catches X%.

{catch.to_markdown(index=False, floatfmt=(".0f", ".1f"))}
"""
before = REPORT.read_text().split("\n## Model A")[0].replace("Model A metrics: added in Task 2.\n", "").rstrip()
REPORT.write_text(before + "\n\n" + section)
print(metrics.round(4).to_string(), "\n\n", calib.round(3).to_string(), "\n\n", catch.round(1).to_string(index=False))
