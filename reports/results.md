# Results: does the borrower's note help predict default?

**Finding:** Text is not shown to help: both 95% ranges for the AUC gain include 0, so any gain could be luck.

Same loans for every model: the 25,000 loans whose notes Claude read (prompt `v2`, a sample stratified
by year), 14,197 for training (2007-2012) and 10,803 for testing (2013), 0 dropped.
Settings `XGB_PARAMS`, seed 0. Only the inputs differ: A has 42 number columns, B adds Claude's six fields
(14 columns), C adds 20 PCA numbers from `paraphrase-multilingual-MiniLM-L12-v2` (PCA fit on training notes only).

## Test results (2013, 10,803 loans, default rate 0.152)

|                                          |   roc_auc |   pr_auc |   brier |
|:-----------------------------------------|----------:|---------:|--------:|
| A: numbers only                          |    0.6816 |   0.2686 |  0.1232 |
| B: + Claude's 6 fields                   |    0.6820 |   0.2685 |  0.1232 |
| C: + 20 embedding numbers                |    0.6808 |   0.2578 |  0.1243 |
| (ref) Task 2 Model A, all training loans |    0.6916 |   0.2811 |  0.1210 |

The reference row is the Task 2 model, trained on all training loans with or without a note. It shows what more
training data buys; it is not part of the A/B/C comparison.

## Is the gain real? (paired bootstrap, 1,000 redraws of the 2013 test loans)

|       |   AUC gain |   95% range low |   95% range high | redraws won   | text helps? (whole range > 0)   |
|:------|-----------:|----------------:|-----------------:|:--------------|:--------------------------------|
| B - A |    +0.0004 |         -0.0032 |          +0.0042 | 58%           | not shown                       |
| C - A |    -0.0009 |         -0.0080 |          +0.0062 | 40%           | not shown                       |

## Side check: without Lending Club's grade

Not the main result. A and B again, without `grade`, `sub_grade`, `int_rate`, `installment` (`installment` goes too: with amount and term
it reveals the interest rate, which is set from the grade). If text helps here but not above, the notes carry risk
signal that the grade already captures.

|                 |   roc_auc |   pr_auc |   brier |
|:----------------|----------:|---------:|--------:|
| A without grade |    0.6646 |   0.2578 |  0.1244 |
| B without grade |    0.6683 |   0.2541 |  0.1248 |

|                     |   AUC gain |   95% range low |   95% range high | redraws won   | text helps? (whole range > 0)   |
|:--------------------|-----------:|----------------:|-----------------:|:--------------|:--------------------------------|
| B - A without grade |    +0.0037 |         -0.0007 |          +0.0083 | 95%           | not shown                       |

## Default rate by Claude's fields (training loans, 14,197)

| field                   | value              |   loans |   default_rate |
|:------------------------|:-------------------|--------:|---------------:|
| financial_stress        | 0                  |  11,584 |          0.157 |
| financial_stress        | 1                  |   2,423 |          0.169 |
| financial_stress        | 2                  |     190 |          0.258 |
| plan_specificity        | 0                  |   1,287 |          0.168 |
| plan_specificity        | 1                  |   8,940 |          0.166 |
| plan_specificity        | 2                  |   3,970 |          0.145 |
| mentions_other_debt     | False              |   3,542 |          0.165 |
| mentions_other_debt     | True               |  10,655 |          0.158 |
| employment_mentioned    | False              |   9,517 |          0.159 |
| employment_mentioned    | True               |   4,680 |          0.162 |
| income_change_mentioned | False              |  13,679 |          0.160 |
| income_change_mentioned | True               |     518 |          0.156 |
| loan_reason             | business           |     613 |          0.294 |
| loan_reason             | car                |     547 |          0.091 |
| loan_reason             | credit_card        |   5,443 |          0.135 |
| loan_reason             | debt_consolidation |   4,287 |          0.188 |
| loan_reason             | education          |     124 |          0.202 |
| loan_reason             | home               |     998 |          0.164 |
| loan_reason             | major_purchase     |     719 |          0.090 |
| loan_reason             | medical            |     270 |          0.178 |
| loan_reason             | other              |   1,196 |          0.166 |
