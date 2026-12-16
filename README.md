# Credit Risk Copilot

A credit-decision assistant for a fictional Indonesian lender. An XGBoost model predicts whether a borrower will
default, SHAP gives the model's real reasons for each applicant, and Claude turns those reasons into a short note
for a loan analyst through a hand-written tool-calling loop. Claude also reads each borrower's own written loan
description, to test a research question: **does what borrowers write help predict default?**

**Data note:** there is no public Indonesian loan dataset with borrower text, so US
[Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) loans from 2007-2013 stand in. The data
is not stored in this repo.

## How it works

```
Lending Club loans (2007-2013)
  │  only columns known on application day (allow-list + deny-list, tested)
  ▼
XGBoost  ── learns on 2007-2012, tested on 2013 (time split, never random)
  │
  ├─► risk score per applicant
  └─► SHAP: which columns pushed this applicant's risk up or down
          │
          ▼
Claude agent ── calls get_risk_explanation(applicant_id) → our code runs the model + SHAP
          │
          ▼
Short analyst note: decision, risk %, top reasons (only the reasons the tool returned)

Borrower's own note ──► Claude (structured output, 6 fixed fields) ──► extra model inputs (Model B: not shown to help)
```

## Results

### Model A: application numbers only

**Model A** uses application numbers only, with no text. Trained on 95,902 loans (2007-2012) and tested on 2013:

| Test group | Loans | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| All 2013 loans | 134,804 | 0.689 | 0.280 | 0.124 |
| 2013 loans with a borrower note | 45,260 | 0.697 | 0.277 | 0.120 |

- Rejecting the riskiest 10% of applicants catches 22% of defaulters (random rejection catches 10%); the riskiest
  30% catches 52%.
- Predicted risk is in the right order but a little high in every group (e.g. top group: 38% predicted, 34% actual).
  The training years include 2007-2008, when defaults were much higher.
- Full numbers: [`reports/baseline.md`](reports/baseline.md). Charts:
  [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb), [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb).

### Does the borrower's note help? (Part 1)

Claude (Haiku 5.5, Message Batches API) read 25,000 borrower notes, a sample spread evenly across years, into six
fields. A hand check of 20 fresh notes agreed with Claude on 94% of answers
([v2 spot check](reports/extraction_spotcheck_v2.md); the first check, [v1](reports/extraction_spotcheck_v1.md), was
91% and led to sharper rules). Three models then learned on the same 14,197 loans (2007-2012) and were tested on the
same 10,803 (2013). Only the inputs differ:

| Model | Inputs | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| A | application numbers | 0.6816 | 0.2686 | 0.1232 |
| B | A + Claude's six fields | 0.6820 | 0.2685 | 0.1232 |
| C | A + 20 numbers from a text-embedding model (MiniLM) | 0.6808 | 0.2578 | 0.1243 |

Is a gain more than luck? A paired bootstrap redraws the 2013 test loans 1,000 times. The rule, set before seeing
the results: text helps only if the whole middle-95% range of the AUC gain is above 0.

| Gain | AUC gain | 95% range | Redraws won |
|---|---|---|---|
| B − A | +0.0004 | −0.0032 to +0.0042 | 58% |
| C − A | −0.0009 | −0.0080 to +0.0062 | 40% |

**Finding: the text is not shown to help.** What borrowers write does carry risk signal, but it seems not to be new:
the likely reason is that Lending Club's grade and loan purpose already hold it (suggestive, not proven).

- Signal is there: notes Claude rated as high financial stress defaulted 25.8% of the time (15.7% for no stress);
  business loans 29.4%, car and major-purchase loans about 9% (training loans).
- Without the grade columns, B gains +0.0037 and wins 95% of redraws, but the range still starts just below 0
  (−0.0007): closer, still not shown.
- Model B leans on Claude's `credit_card` reason and in turn leans less on Lending Club's own
  `purpose=credit_card` column: partly a swap, not an addition ([`notebooks/04_results.ipynb`](notebooks/04_results.ipynb)).
- More data beats text: Model A trained on all 95,902 training loans scores 0.6916 on the same 10,803 test loans.

So in this project Claude's job is explaining decisions, not predicting them. Full numbers:
[`reports/results.md`](reports/results.md). Charts: [`notebooks/03_text_signals.ipynb`](notebooks/03_text_signals.ipynb),
[`notebooks/04_results.ipynb`](notebooks/04_results.ipynb).

## Example: the agent on one 2013 applicant

What the tool returned to Claude (the only reasons it may use):

| Reason | Applicant's value | Effect on risk |
|---|---|---|
| loan term | 60 months | up |
| sub-grade | C4 | up |
| public records | 1 | up |
| annual income | $52,000 | up |
| loan amount | $18,650 | up |

Claude's note (predicted risk 31.2%):

> **Decline.** Applicant 6185845 has a 31.2% predicted probability of default, above our 25% decline threshold. The
> main drivers all raise risk: a 60-month loan term, a C4 sub-grade, and one public record on file. Annual income of
> $52,000 and the $18,650 loan amount also add some risk.

## Design choices

- **No leakage:** an allow-list of application-day columns and a deny-list of after-the-fact columns (payments,
  recoveries) live in [`src/copilot/data.py`](src/copilot/data.py); deny-list columns are never even loaded.
- **Time split:** learn on the past, test on the future, as a lender would.
- **Structured output:** Claude fills a fixed six-field form (Pydantic schema), so code can use the answer directly.
  Refusals and truncated answers become "no answer" instead of crashing a run.
- **Hand-written tool loop** in [`src/copilot/agent.py`](src/copilot/agent.py), no agent framework: unknown applicants
  return an error result to Claude, and the loop stops after 5 rounds.
- **Checked before spending:** Claude's answers were hand-checked on random notes before the paid batch. Rules fixed
  from the first 50 notes were re-tested on 20 new notes, not the same 50. Bulk scripts print a cost estimate and
  send nothing without `--yes`.
- **Fair comparison:** A, B and C use exactly the same loans and settings, and the "does text help" rule was written
  down before the results.
- **Tests first:** 30 tests, with fake Claude clients so they run offline and free.

## Related work

Sanz-Guerrero & Arroyo (2024), [*Credit Risk Meets Large Language Models*](https://arxiv.org/abs/2401.16458), add a
fine-tuned BERT score from Lending Club loan descriptions to XGBoost and report a small AUC gain. This project asks
the same question differently: Claude reads each description into readable fields instead of one score, the test is
a time split rather than a random split, Lending Club's own grade stays in the baseline, and a bootstrap confidence
interval checks whether any gain is more than luck. Here, no gain was shown.

## How to run

```bash
uv sync
# Download accepted_2007_to_2018Q4.csv.gz from the Kaggle link above into data/raw/
uv run python scripts/01_prepare_data.py     # clean data -> data/processed/loans.parquet
uv run python scripts/02_train_baseline.py   # Model A -> reports/baseline.md
uv run pytest                                # 30 tests, no network

# The agent needs an Anthropic API key: copy .env.example to .env and fill it in
uv run python scripts/03_demo_agent.py             # lists example applicant ids (no API call)
uv run python scripts/03_demo_agent.py 6185845     # one live call

# Part 1 experiment (needs the API key; spends money only where marked)
uv run python scripts/04_extract_batch.py --sample 25000         # cost estimate only, sends nothing
uv run python scripts/04_extract_batch.py --sample 25000 --yes   # submit the batch (paid, about $2)
uv run python scripts/04_extract_batch.py --collect              # fetch results when the batch is done
uv run python scripts/05_spotcheck.py export 20                  # Claude reads 20 notes (paid, < 1 cent); blank sheet to label
uv run python scripts/05_spotcheck.py score                      # agreement -> reports/extraction_spotcheck_<version>.md
uv run python scripts/06_compare_models.py                       # Models A, B, C -> reports/results.md (no API calls)
```

## Status

- Part 1 complete: data pipeline, Model A baseline, SHAP reasons, tool-calling agent, Claude reading 25,000 borrower
  notes (with hand spot checks), and Models B and C vs Model A with bootstrap ranges.
- Next (Part 2): search over a written lending policy (RAG) with cited rules, and an evaluation of the analyst notes
  for made-up reasons or rules, before and after improvements.
