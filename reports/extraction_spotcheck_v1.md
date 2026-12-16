# Extraction spot check

Model `claude-haiku-5-5`, prompt `v1`. 50 random notes, labelled by hand without seeing Claude's answers, then reviewed against the written rules with Claude Opus; the author accepted or rejected each suggested correction (26 cells changed). Agreement = share of notes where Claude's answer equals the hand label.

|                         | agreement   | pass (>= 80%)   |
|:------------------------|:------------|:----------------|
| mentions_other_debt     | 98%         | yes             |
| loan_reason             | 82%         | yes             |
| financial_stress        | 92%         | yes             |
| plan_specificity        | 88%         | yes             |
| employment_mentioned    | 92%         | yes             |
| income_change_mentioned | 96%         | yes             |

## What it found

26 disagreements out of 300 answers (91% overall). 8 were one habit: notes that "consolidate" only credit cards were labelled
`debt_consolidation` although the prompt says `credit_card`. About 10 came from labelling rules the prompt did not state
yet (judge stress by the situation now; pick the main purpose; own business counts as employment; income or business
sales are not plan numbers; a spouse's job does not count). These rules went into prompt v2.
