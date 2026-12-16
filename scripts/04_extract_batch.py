"""Task 5: Claude reads every borrower note in one Batch API job.

uv run python scripts/04_extract_batch.py                 # count notes, measure tokens, print cost. Sends nothing.
uv run python scripts/04_extract_batch.py --sample 25000  # same, for a sample spread evenly across years
uv run python scripts/04_extract_batch.py --yes [--sample N]  # actually submit (spends money)
uv run python scripts/04_extract_batch.py --collect       # fetch results -> text_signals_<prompt version>.parquet
"""

import argparse
import sys
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

from copilot.extract import (MODEL, PROMPT_VERSION, build_batch_requests, estimate_cost,
                             parse_batch_results)

PROCESSED = Path("data/processed")
BATCH_ID_FILE = PROCESSED / "batch_id.txt"
OUT = PROCESSED / f"text_signals_{PROMPT_VERSION}.parquet"
BATCH_LIMIT = 100_000  # the Batch API takes at most 100k requests per batch
OUT_TOKENS = 60  # a filled 6-field form is about 50-60 tokens

parser = argparse.ArgumentParser()
parser.add_argument("--sample", type=int, help="read only this many notes, same share from each year")
parser.add_argument("--yes", action="store_true", help="submit the batch (spends money)")
parser.add_argument("--collect", action="store_true", help="download results of the submitted batch")
args = parser.parse_args()

load_dotenv()
client = anthropic.Anthropic()

if args.collect:
    batch = client.messages.batches.retrieve(BATCH_ID_FILE.read_text().strip())
    print(f"batch {batch.id}: {batch.processing_status}, {batch.request_counts}")
    if batch.processing_status != "ended":
        sys.exit("Not finished yet. Run --collect again later.")
    signals, counts = parse_batch_results(client.messages.batches.results(batch.id))
    signals.to_parquet(OUT)
    print(f"wrote {OUT}: {len(signals):,} rows")
    print("counts:", counts)
    sys.exit()

loans = pd.read_parquet(PROCESSED / "loans.parquet", columns=["id", "issue_year", "has_text", "desc_clean"])
notes = loans[loans["has_text"]]
if args.sample:
    notes = notes.groupby("issue_year").sample(frac=args.sample / len(notes), random_state=0)
requests = build_batch_requests(notes)
print(f"notes to read: {len(requests):,}")
print(notes.groupby("issue_year").size().to_string())

# Measure real input tokens on 20 random requests (count_tokens is free), then average.
probe = pd.Series(requests).sample(20, random_state=0)
in_tokens = sum(client.messages.count_tokens(**{k: v for k, v in r["params"].items() if k != "max_tokens"}).input_tokens
                for r in probe) / len(probe)
cost = estimate_cost(len(requests), round(in_tokens), OUT_TOKENS)
print(f"model {MODEL}, prompt {PROMPT_VERSION}: ~{in_tokens:.0f} input tokens per note, ~{OUT_TOKENS} output")
print(f"estimated cost: ${cost:.2f}")

if len(requests) > BATCH_LIMIT:
    sys.exit(f"Too many for one batch (limit {BATCH_LIMIT:,}). Use --sample.")
if not args.yes:
    sys.exit("Nothing sent. Re-run with --yes to submit.")

batch = client.messages.batches.create(requests=requests)
BATCH_ID_FILE.write_text(batch.id)
print(f"submitted batch {batch.id} (saved to {BATCH_ID_FILE}). Run --collect later.")
