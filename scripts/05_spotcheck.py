"""Task 5 spot check: does Claude read notes the way a human does? Run BEFORE the paid batch.

uv run python scripts/05_spotcheck.py export [N]  # Claude reads N fresh notes (default 20, < 1 cent); blank sheet for you
   ...fill in data/processed/spotcheck_to_label_<version>.csv by hand, without looking at Claude's answers...
uv run python scripts/05_spotcheck.py score       # per-field agreement -> reports/extraction_spotcheck_<version>.md
Every file carries PROMPT_VERSION, so a new prompt never overwrites an earlier check.
"""

import sys
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

from copilot.extract import (MODEL, PROMPT_VERSION, TextSignals, extract_one, field_agreement,
                             normalize_label)

PROCESSED = Path("data/processed")
TO_LABEL = PROCESSED / f"spotcheck_to_label_{PROMPT_VERSION}.csv"  # notes + blank columns, for you (git-ignored)
CLAUDE = PROCESSED / f"spotcheck_claude_{PROMPT_VERSION}.csv"  # Claude's answers, kept apart until scoring
REPORT = Path(f"reports/extraction_spotcheck_{PROMPT_VERSION}.md")
FIELDS = list(TextSignals.model_fields)
PASS_MARK = 0.80

mode = sys.argv[1] if len(sys.argv) > 1 else ""

if mode == "export":
    if TO_LABEL.exists():
        sys.exit(f"{TO_LABEL} already exists. Refusing to overwrite your labels.")
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    # Fresh notes only: never a note labelled in an earlier check (the rules were written from those).
    seen = {i for f in PROCESSED.glob("spotcheck_to_label_v*.csv")
            for i in pd.read_csv(f, sep=None, engine="python", usecols=["id"])["id"]}
    load_dotenv()
    client = anthropic.Anthropic()
    loans = pd.read_parquet(PROCESSED / "loans.parquet", columns=["id", "has_text", "desc_clean"])
    loans["id"] = loans["id"].astype(int)
    notes = loans[loans["has_text"] & ~loans["id"].isin(seen)].sample(N, random_state=42).set_index("id")
    answers = {}
    for i, (loan_id, note) in enumerate(notes["desc_clean"].items(), 1):
        signals = extract_one(client, note)
        answers[loan_id] = signals.model_dump() if signals else dict.fromkeys(FIELDS, "FAILED")
        print(f"{i}/{N}", end="\r")
    pd.DataFrame.from_dict(answers, orient="index").rename_axis("id").to_csv(CLAUDE)
    sheet = notes[["desc_clean"]].rename(columns={"desc_clean": "note"})
    for f in FIELDS:
        sheet[f] = ""
    sheet.to_csv(TO_LABEL)
    print(f"\nClaude's answers saved (don't open yet): {CLAUDE}")
    print(f"Your sheet: {TO_LABEL}  -> fill in the 6 columns, then run: score")

elif mode == "score":
    human = pd.read_csv(TO_LABEL, sep=None, engine="python", index_col="id")  # Numbers/Excel may export ";"
    claude = pd.read_csv(CLAUDE, index_col="id")
    blank = human[FIELDS].isna().any(axis=1).sum()
    if blank:
        sys.exit(f"{blank} rows still have blank cells. Finish labelling first.")
    agreement = field_agreement(human, claude)
    table = pd.DataFrame({"agreement": agreement.map("{:.0%}".format),
                          "pass (>= 80%)": agreement.ge(PASS_MARK).map({True: "yes", False: "NO"})})
    REPORT.write_text(
        f"# Extraction spot check\n\n"
        f"Model `{MODEL}`, prompt `{PROMPT_VERSION}`. {len(claude)} random notes, labelled by hand "
        f"without seeing Claude's answers, then reviewed against the written rules with Claude Opus; "
        f"the author accepted or rejected each suggested correction. "
        f"Agreement = share of notes where Claude's answer equals the hand label.\n\n"
        f"{table.to_markdown()}\n")
    print(table.to_string())
    print(f"\nwrote {REPORT}")
    # Disagreements, for discussion. Printed only: note text never goes into reports/ (public repo).
    for f in agreement[agreement < 1].index:
        for loan_id in human.index[human[f].map(normalize_label) != claude.loc[human.index, f].map(normalize_label)]:
            print(f"\n[{f}] loan {loan_id}: you={human.loc[loan_id, f]!r}  claude={claude.loc[loan_id, f]!r}\n"
                  f"  {human.loc[loan_id, 'note']}")

else:
    sys.exit(__doc__)
