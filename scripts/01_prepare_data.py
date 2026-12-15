"""Raw Lending Club CSV -> data/processed/loans.parquet, plus a per-year summary.

Usage: uv run python scripts/01_prepare_data.py [path/to/accepted_2007_to_2018Q4.csv.gz]
"""

import sys
from pathlib import Path

import pandas as pd

from copilot.data import APPLICATION_COLUMNS, clean_desc, make_target

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/accepted_2007_to_2018Q4.csv.gz")
OUT = Path("data/processed/loans.parquet")
YEARS = range(2007, 2014)
# Deny-list columns are never read: only these leave the file.
USECOLS = ["id", "issue_d", "loan_status", "desc", *APPLICATION_COLUMNS]

parts = []
for chunk in pd.read_csv(RAW, usecols=USECOLS, dtype=str, chunksize=200_000):
    chunk["issue_year"] = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce").dt.year
    parts.append(chunk[chunk["issue_year"].isin(YEARS)])
df = make_target(pd.concat(parts, ignore_index=True))

df["desc_clean"] = df["desc"].map(clean_desc)
df["has_text"] = df["desc_clean"].str.len() >= 20
df["issue_year"] = df["issue_year"].astype(int)
# issue_d stays: to_numeric_features needs it for years of credit history.
df = df[["id", "issue_year", "issue_d", "default", "desc_clean", "has_text", *APPLICATION_COLUMNS]]

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUT, index=False)

summary = df.groupby("issue_year").agg(loans=("id", "size"), default_rate=("default", "mean"),
                                       share_with_text=("has_text", "mean"))
print(summary.round(3).to_string())
print(f"\n{len(df):,} resolved loans, {df['has_text'].sum():,} with a note -> {OUT}")
