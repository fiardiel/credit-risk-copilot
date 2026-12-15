# Baseline (Model A)

**Test year: 2013.** Train on 2007-2012, test on 2013 (the latest year that still has borrower notes).
Never a random split: the model learns from the past and is tested on the future.

## Data (from `scripts/01_prepare_data.py`)

230,706 resolved loans (Fully Paid or Charged Off), 104,772 with a usable note (20+ characters after cleaning).

| Year | Loans | Default rate | Share with a note |
|---|---|---|---|
| 2007 | 603 | 0.262 | 0.919 |
| 2008 | 2,393 | 0.207 | 0.975 |
| 2009 | 5,281 | 0.137 | 0.936 |
| 2010 | 12,537 | 0.140 | 0.647 |
| 2011 | 21,721 | 0.152 | 0.568 |
| 2012 | 53,367 | 0.162 | 0.586 |
| 2013 | 134,804 | 0.156 | 0.336 |

Model A metrics: added in Task 2.
