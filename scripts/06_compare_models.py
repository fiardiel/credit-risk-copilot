"""Task 6: does the borrower's note help predict default? Models A, B, C on the SAME loans; write reports/results.md.

A = numbers only, B = A + Claude's six fields, C = A + 20 numbers from a sentence-embedding model.
Same loans (the 25k with Claude's fields), same 2007-2012 / 2013 split, same XGB_PARAMS. Only the inputs differ.

Usage: uv run python scripts/06_compare_models.py   (no API calls; the embedding model runs on this laptop)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

from copilot.data import time_split, to_numeric_features
from copilot.embed import EMBED_MODEL, embed_texts
from copilot.extract import PROMPT_VERSION, TextSignals
from copilot.model import evaluate, train_model
from copilot.stats import bootstrap_auc_diff, bootstrap_auc_diffs

TEST_YEAR = 2013
PROCESSED = Path("data/processed")
REPORT = Path("reports/results.md")
EMBED_CACHE = PROCESSED / f"embeddings_{EMBED_MODEL}.npy"
PCA_DIMS = 20
REASONS = list(TextSignals.model_fields["loan_reason"].annotation.__args__)


def signal_features(s: pd.DataFrame) -> pd.DataFrame:
    """Claude's six fields as numbers: yes/no -> 1/0, levels stay 0-2, loan_reason -> one column per reason."""
    out = s[["mentions_other_debt", "employment_mentioned", "income_change_mentioned"]].astype(int)
    out[["financial_stress", "plan_specificity"]] = s[["financial_stress", "plan_specificity"]].astype(int)
    for r in REASONS:  # fixed list, so train and test always get the same columns
        out[f"loan_reason={r}"] = (s["loan_reason"] == r).astype(int)
    return out.add_prefix("text_")


# --- the same loans for every model ---
loans = pd.read_parquet(PROCESSED / "loans.parquet").astype({"id": int}).set_index("id")
signals = pd.read_parquet(PROCESSED / f"text_signals_{PROMPT_VERSION}.parquet")
df = loans.loc[signals.index].sort_index()  # only loans Claude read successfully
df = df[df["has_text"]]
dropped = len(signals) - len(df)  # Claude's answers whose loan has no usable note (should be 0)
signals = signals.loc[df.index]
train, test = time_split(df, TEST_YEAR)
y_train, y_test = train["default"], test["default"]

X_a = to_numeric_features(df)
X_b = X_a.join(signal_features(signals))
vectors = embed_texts(df["desc_clean"].tolist(), EMBED_CACHE)
is_train = (df["issue_year"] < TEST_YEAR).to_numpy()
pca = PCA(n_components=PCA_DIMS, random_state=0).fit(vectors[is_train])  # fit on train only: no peeking at 2013
X_c = X_a.join(pd.DataFrame(pca.transform(vectors), index=df.index).add_prefix("emb_"))

models, probs, rows = {}, {}, {}
for name, X in {"A: numbers only": X_a, "B: + Claude's 6 fields": X_b, "C: + 20 embedding numbers": X_c}.items():
    models[name] = train_model(X.loc[train.index], y_train)
    probs[name] = models[name].predict_proba(X.loc[test.index])[:, 1]
    rows[name] = evaluate(models[name], X.loc[test.index], y_test)

# Reference only: the Task 2 Model A (trained on all 95,902 loans) on these same test loans.
full_a = XGBClassifier()
full_a.load_model(PROCESSED / "model_a.json")
features = json.loads((PROCESSED / "model_a_features.json").read_text())
rows["(ref) Task 2 Model A, all training loans"] = evaluate(full_a, X_a.loc[test.index, features], y_test)

metrics = pd.DataFrame(rows).T[["roc_auc", "pr_auc", "brier"]]
a, b, c = probs.values()


def gain_row(p_a, p_b):
    """One bootstrap table row: AUC gain of B over A, its 95% range, and the share of redraws B won."""
    mean, lo, hi = bootstrap_auc_diff(y_test, p_a, p_b, n=1000, seed=0)
    won = (bootstrap_auc_diffs(y_test, p_a, p_b, n=1000, seed=0) > 0).mean()  # same seed, same redraws
    return {"AUC gain": mean, "95% range low": lo, "95% range high": hi, "redraws won": f"{won:.0%}",
            "text helps? (whole range > 0)": "yes" if lo > 0 else "not shown"}


diffs = pd.DataFrame({"B - A": gain_row(a, b), "C - A": gain_row(a, c)}).T

# Side check: without Lending Club's own risk verdict, does the text help? (Is the text signal true but not new?)
# installment goes too: with loan_amnt and term it gives back int_rate, and int_rate is set from grade.
GRADE_COLS = ["grade", "sub_grade", "int_rate", "installment"]
nog = {}
for name, X in {"A without grade": X_a, "B without grade": X_b}.items():
    X = X.drop(columns=GRADE_COLS)
    m = train_model(X.loc[train.index], y_train)
    nog[name] = (m.predict_proba(X.loc[test.index])[:, 1], evaluate(m, X.loc[test.index], y_test))
nog_metrics = pd.DataFrame({k: v[1] for k, v in nog.items()}).T[["roc_auc", "pr_auc", "brier"]]
nog_diff = pd.DataFrame({"B - A without grade": gain_row(nog["A without grade"][0], nog["B without grade"][0])}).T

# Saved for notebooks/04_results.ipynb (git-ignored data/), so the notebook never retrains.
pd.DataFrame({"default": y_test, "A": a, "B": b, "C": c, "A_no_grade": nog["A without grade"][0],
              "B_no_grade": nog["B without grade"][0]}, index=test.index).to_parquet(PROCESSED / "predictions_test.parquet")
models["B: + Claude's 6 fields"].save_model(PROCESSED / "model_b.json")
models["A: numbers only"].save_model(PROCESSED / "model_a_task6.json")  # A on the same 14,197 loans, for SHAP ranks
X_b.loc[test.index].to_parquet(PROCESSED / "features_b_test.parquet")

# Default rate by Claude's field values, on the training loans (descriptive; no model involved).
by_signal = []
for f in ["financial_stress", "plan_specificity", "mentions_other_debt", "employment_mentioned",
          "income_change_mentioned", "loan_reason"]:
    g = pd.DataFrame({"value": signals.loc[train.index, f].astype(str), "default": y_train}).groupby("value")["default"]
    by_signal.append(pd.DataFrame({"field": f, "loans": g.size(), "default_rate": g.mean()}).reset_index())
by_signal = pd.concat(by_signal)[["field", "value", "loans", "default_rate"]]

helped = [k[0] for k, v in diffs["text helps? (whole range > 0)"].items() if v == "yes"]
finding = (f"Text helps: model(s) {' and '.join(helped)} beat the numbers-only model on every 95% bootstrap range."
           if helped else
           "Text is not shown to help: both 95% ranges for the AUC gain include 0, so any gain could be luck.")

REPORT.write_text(f"""# Results: does the borrower's note help predict default?

**Finding:** {finding}

Same loans for every model: the {len(df):,} loans whose notes Claude read (prompt `{PROMPT_VERSION}`, a sample stratified
by year), {len(train):,} for training (2007-2012) and {len(test):,} for testing (2013), {dropped} dropped.
Settings `XGB_PARAMS`, seed 0. Only the inputs differ: A has {X_a.shape[1]} number columns, B adds Claude's six fields
({X_b.shape[1] - X_a.shape[1]} columns), C adds {PCA_DIMS} PCA numbers from `{EMBED_MODEL}` (PCA fit on training notes only).

## Test results (2013, {len(test):,} loans, default rate {y_test.mean():.3f})

{metrics.to_markdown(floatfmt=".4f")}

The reference row is the Task 2 model, trained on all training loans with or without a note. It shows what more
training data buys; it is not part of the A/B/C comparison.

## Is the gain real? (paired bootstrap, 1,000 redraws of the 2013 test loans)

{diffs.to_markdown(floatfmt="+.4f")}

## Side check: without Lending Club's grade

Not the main result. A and B again, without `{"`, `".join(GRADE_COLS)}` (`installment` goes too: with amount and term
it reveals the interest rate, which is set from the grade). If text helps here but not above, the notes carry risk
signal that the grade already captures.

{nog_metrics.to_markdown(floatfmt=".4f")}

{nog_diff.to_markdown(floatfmt="+.4f")}

## Default rate by Claude's fields (training loans, {len(train):,})

{by_signal.to_markdown(index=False, floatfmt=".3f", intfmt=",")}
""")
print(metrics.round(4).to_string(), "\n\n", diffs.to_string(), "\n\n", finding)
print("\nside check, no grade:\n", nog_metrics.round(4).to_string(), "\n", nog_diff.to_string())
