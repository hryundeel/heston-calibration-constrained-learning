# 0006. Split in time, with both stress periods in the test set

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.5

## Context

The market data are end-of-day SPX quotes from January 2010 to December 2023: 3,499 trading days, of which 12 are dated on days the exchange was closed and are dropped in cleaning. Consecutive days produce nearly identical surfaces, so a random split would put near-copies of test surfaces into training. The test period should contain the situation the market-data term is meant for: real surfaces drifting away from what the networks saw in training. The early years are thin (a few hundred usable quotes a day in 2010, against several thousand in 2023), and the two stress episodes of the period are COVID (2020) and the rate hikes of 2022.

## Options

1. **70/15/15 in time:** train 2010–2019, validate 2020, test 2021–2023. Tunes λ on the most extreme year of the period.
2. **Stress in test:** train 2010–2018, validate 2019, test 2020–2023. Tests on both stress episodes after tuning on an ordinary year.
3. **Walk-forward:** expanding training windows, testing each year from 2020 to 2023. The most robust, but it multiplies the 90-run grid by four or more.
4. **Recent data only:** train 2015–2019, validate 2020, test 2021–2023. Drops the thin years but halves the training days and still tunes on COVID.

## Decision

Option 2, with a gap of 21 trading days at each boundary:

| Period | Dates | Trading days, before the gap |
|---|---|---|
| Train | 2010-01-04 to 2018-12-31 | about 2,250 |
| Validation | 2019-01-02 to 2019-12-31 | 247 |
| Test | 2020-01-02 to 2023-12-29 | about 990 |

The last 21 trading days of the training period and of the validation period are dropped, so no surface used for training or tuning is a near-copy of one used for validation or testing. Test results are also reported per year, so calm and stressed behaviour can be seen separately.

**Leakage** is any of the following:

1. a validation or test date appearing in a training batch;
2. the quote positions of a validation or test date being used as a synthetic layout; synthetic surfaces use training-day layouts only;
3. any constant fitted on non-training data, such as normalisation, prior bounds fitted to calibrations, or grid ranges;
4. any choice made by looking at test results; λ, the learning rate and other settings are tuned on validation only. The classical baseline learns nothing and runs on test directly.

## Consequences

- Task 5.4 tests rules 1 and the gap automatically; rule 2 is tested with the synthetic generator (6.2).
- The thesis states the periods and the gap in Chapter 2 and the per-year breakdown in Chapter 3.
- Walk-forward evaluation is listed as future work in the threats to validity.
