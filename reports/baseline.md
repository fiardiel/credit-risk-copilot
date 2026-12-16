# Baseline (Model A)

**Test year: 2013.** Train on 2007-2012, test on 2013 (the latest year that still has borrower notes).
Never a random split: the model learns from the past and is tested on the future.

## Data (from `scripts/01_prepare_data.py`)

230,706 resolved loans (Fully Paid or Charged Off), 104,744 with a usable note (20+ characters after cleaning).

| Year | Loans | Default rate | Share with a note |
|---|---|---|---|
| 2007 | 603 | 0.262 | 0.919 |
| 2008 | 2,393 | 0.207 | 0.975 |
| 2009 | 5,281 | 0.137 | 0.931 |
| 2010 | 12,537 | 0.140 | 0.647 |
| 2011 | 21,721 | 0.152 | 0.568 |
| 2012 | 53,367 | 0.162 | 0.586 |
| 2013 | 134,804 | 0.156 | 0.336 |

## Model A (numbers only)

Trained on 95,902 loans (2007-2012), 42 input columns. Settings: `XGB_PARAMS` in
`src/copilot/model.py`, seed 0.

|                        |       n |   default_rate |   roc_auc |   pr_auc |   brier |
|:-----------------------|--------:|---------------:|----------:|---------:|--------:|
| All 2013 loans         | 134,804 |         0.1560 |    0.6894 |   0.2799 |  0.1240 |
| 2013 loans with a note |  45,260 |         0.1505 |    0.6968 |   0.2772 |  0.1200 |

### Calibration (all 2013 loans, 10 equal groups by predicted risk)

|   group |      n |   mean_predicted |   actual_default_rate |
|--------:|-------:|-----------------:|----------------------:|
|       1 | 13,481 |            0.042 |                 0.036 |
|       2 | 13,480 |            0.074 |                 0.064 |
|       3 | 13,480 |            0.095 |                 0.086 |
|       4 | 13,481 |            0.116 |                 0.109 |
|       5 | 13,480 |            0.139 |                 0.132 |
|       6 | 13,480 |            0.164 |                 0.151 |
|       7 | 13,481 |            0.192 |                 0.177 |
|       8 | 13,480 |            0.227 |                 0.212 |
|       9 | 13,480 |            0.275 |                 0.254 |
|      10 | 13,481 |            0.383 |                 0.339 |

### Catch rate (all 2013 loans)

Reject the riskiest X% of applicants by predicted risk: what share of all defaulters does that catch? Rejecting at
random catches X%.

|   % rejected (riskiest first) |   % of defaulters caught |
|------------------------------:|-------------------------:|
|                            10 |                     21.7 |
|                            20 |                     38.1 |
|                            30 |                     51.6 |
|                            50 |                     72.7 |
