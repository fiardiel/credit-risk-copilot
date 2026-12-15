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

Borrower's own note ──► Claude (structured output, 6 fixed fields) ──► extra model inputs (experiment in progress)
```

## Results so far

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
- **Tests first:** 20 tests, with fake Claude clients so they run offline and free.

## Related work

Sanz-Guerrero & Arroyo (2024), [*Credit Risk Meets Large Language Models*](https://arxiv.org/abs/2401.16458), add a
fine-tuned BERT score from Lending Club loan descriptions to XGBoost and report a small AUC gain. This project asks
the same question differently: Claude reads each description into readable fields instead of one score, the test is
a time split rather than a random split, Lending Club's own grade stays in the baseline, and a bootstrap confidence
interval checks whether any gain is more than luck.

## How to run

```bash
uv sync
# Download accepted_2007_to_2018Q4.csv.gz from the Kaggle link above into data/raw/
uv run python scripts/01_prepare_data.py     # clean data -> data/processed/loans.parquet
uv run python scripts/02_train_baseline.py   # Model A -> reports/baseline.md
uv run pytest                                # 20 tests, no network

# The agent needs an Anthropic API key: copy .env.example to .env and fill it in
uv run python scripts/03_demo_agent.py             # lists example applicant ids (no API call)
uv run python scripts/03_demo_agent.py 6185845     # one live call
```

## Status

- Done: data pipeline, Model A baseline, Claude reading borrower notes (structured output), SHAP reasons, tool-calling
  agent.
- In progress (Part 1): Claude reads all borrower notes; Models B (+ Claude's fields) and C (+ text embeddings) vs
  Model A, with bootstrap confidence intervals.
- Next (Part 2): search over a written lending policy (RAG) with cited rules, and an evaluation of the analyst notes
  for made-up reasons or rules, before and after improvements.
