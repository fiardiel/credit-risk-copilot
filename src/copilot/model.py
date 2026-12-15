"""Train and score one XGBoost default model."""

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

# Fixed for Models A, B and C alike (same tuning budget). No scale_pos_weight: keeps probabilities honest.
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", eval_metric="logloss")


def train_model(X: pd.DataFrame, y: pd.Series, seed: int = 0) -> XGBClassifier:
    """Fit XGBoost on X -> y (1 = default)."""
    return XGBClassifier(**XGB_PARAMS, random_state=seed).fit(X, y)


def evaluate(model: XGBClassifier, X: pd.DataFrame, y: pd.Series) -> dict:
    """ROC-AUC, PR-AUC, Brier score, row count and default rate on X, y."""
    p = model.predict_proba(X)[:, 1]
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "n": len(y), "default_rate": float(y.mean())}
