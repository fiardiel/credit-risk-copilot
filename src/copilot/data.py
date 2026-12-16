"""Load Lending Club loans: target, leakage guard, cleaning, time split."""

import html
import re

import pandas as pd

# Known on application day. Only these become model features.
APPLICATION_COLUMNS = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "purpose", "dti", "delinq_2yrs",
    "earliest_cr_line", "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc",
]

# Only known after the loan was given. Never loaded, never a feature.
LEAKAGE_COLUMNS = [
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "out_prncp", "out_prncp_inv", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "debt_settlement_flag", "hardship_flag",
]

# Fixed category lists so train and test always get the same one-hot columns.
CATEGORIES = {
    "home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER", "NONE", "ANY"],
    "verification_status": ["Not Verified", "Source Verified", "Verified"],
    "purpose": ["debt_consolidation", "credit_card", "home_improvement", "other",
                "major_purchase", "small_business", "car", "medical", "moving", "vacation",
                "house", "wedding", "renewable_energy", "educational"],
}

_STATUS_PREFIX = "Does not meet the credit policy. Status:"
_TARGET = {"Fully Paid": 0, "Charged Off": 1}


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add `default` (1 = Charged Off, 0 = Fully Paid); drop loans still running."""
    status = df["loan_status"].str.replace(_STATUS_PREFIX, "", regex=False).str.strip()
    out = df[status.isin(_TARGET)].copy()
    out["default"] = status[out.index].map(_TARGET).astype(int)
    return out


def clean_desc(text) -> str:
    """Borrower note without 'Borrower added on ... >' / '569590 added on ... >' stamps, HTML or extra spaces."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(Borrower|\d+) added on \d{2}/\d{2}/\d{2}\s*>?", " ", text)  # the number looks like a member id
    return re.sub(r"\s+", " ", text).strip()


def _number(s: pd.Series) -> pd.Series:
    """'13.56%', ' 36 months', None -> 13.56, 36, NaN."""
    return pd.to_numeric(s.astype("string").str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")


def to_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """APPLICATION_COLUMNS as all-numeric features (missing stays NaN; XGBoost handles it)."""
    out = pd.DataFrame(index=df.index)
    for col in APPLICATION_COLUMNS:
        if col in ("grade", "sub_grade", "earliest_cr_line", *CATEGORIES):
            continue
        if col == "emp_length":
            out[col] = _number(df[col].astype("string").str.replace("< 1", "0", regex=False))
        else:
            out[col] = _number(df[col])

    # Grade A..G -> 1..7 and sub-grade A1..G5 -> 1..35: ordered, so one number each.
    out["grade"] = df["grade"].map({g: i + 1 for i, g in enumerate("ABCDEFG")})
    sub = df["sub_grade"].astype("string")
    out["sub_grade"] = (out["grade"] - 1) * 5 + pd.to_numeric(sub.str[1], errors="coerce")

    # Years of credit history at application (needs issue_d; NaN without it).
    out["credit_history_years"] = float("nan")
    if "issue_d" in df:
        first = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
        issued = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
        out["credit_history_years"] = (issued - first).dt.days / 365.25

    for col, cats in CATEGORIES.items():
        for cat in cats:
            out[f"{col}={cat}"] = (df[col] == cat).astype(int)
    return out


def time_split(df: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on years before test_year, test on test_year only. Never random."""
    return df[df["issue_year"] < test_year], df[df["issue_year"] == test_year]
