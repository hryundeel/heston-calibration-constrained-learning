# 0008. Implied-volatility RMSE on the test period is the primary metric

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.3

## Context

Real surfaces carry no true parameters, so accuracy on market data can only be measured through prices. Record 0005 fixes the comparison space for training (vega-normalised price errors) and for reporting (exact implied-volatility errors). One metric has to be designated primary before any run; the others describe what the primary metric cannot.

## Options

1. **Implied-volatility RMSE on the test period** (exact inversion). Interpretable in volatility points and measurable on real data.
2. **Parameter error.** Only defined on synthetic surfaces, so it cannot measure the market-data term's purpose.
3. **Vega-normalised price error**, the training loss. Approximate, and a model could be tuned to it directly.

## Decision

**Primary metric:** root mean squared difference, in volatility points, between the implied volatilities of the predicted parameters and the observed implied volatilities, over all cleaned quotes of the test period, with the exact Black inversion.

**Secondary metrics:**
- parameter mean absolute error on held-out synthetic surfaces, per parameter, raw and scaled by the prior bounds;
- day-to-day stability: mean absolute change of the scaled predicted parameters between consecutive test days;
- time to calibrate one surface: median wall-clock time on a laptop CPU, one surface at a time.

Every metric is also reported per test year (2020, 2021, 2022, 2023).

## Consequences

- `hcl.evaluation` computes exactly these metrics for networks and the baseline through one function.
- The noise threshold (record for task 2.6) is applied to the primary metric.
- Chapter 2 states the primary metric; Chapter 3 reports all metrics, with the per-year breakdown.
