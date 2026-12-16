# Extraction spot check

Model `claude-haiku-5-5`, prompt `v2`. 20 random notes, labelled by hand without seeing Claude's answers, then reviewed against the written rules with Claude Opus; the author accepted or rejected each suggested correction (13 cells changed). Agreement = share of notes where Claude's answer equals the hand label.

|                         | agreement   | pass (>= 80%)   |
|:------------------------|:------------|:----------------|
| mentions_other_debt     | 100%        | yes             |
| loan_reason             | 90%         | yes             |
| financial_stress        | 95%         | yes             |
| plan_specificity        | 80%         | yes             |
| employment_mentioned    | 100%        | yes             |
| income_change_mentioned | 100%        | yes             |

## What it found

20 fresh notes, none from the v1 check (the v2 rules were written from those). 7 disagreements out of 120 answers (94% overall):
4 Claude misses (twice it missed a count of debts such as "2 cards"; one "credit cards only" note labelled
`debt_consolidation`; one stress 1 on a plain budget list) and 3 judgment calls. With 20 notes each disagreement moves a field
by 5 points, so per-field numbers are rough. `plan_specificity` is the least reliable field. v2 is the prompt used for the batch.
