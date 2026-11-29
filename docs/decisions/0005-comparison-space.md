# 0005. Train on vega-normalised price errors, report implied-volatility errors

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 4.3

## Context

The market-data term, the classical baseline and the reported accuracy all need a distance between a model surface and a market surface. The natural unit is implied volatility, but computing a model implied volatility means inverting Black's formula. Inside training that inversion sits in the gradient path, which costs time and can be unstable far from the money. The short-maturity and wing quotes are where the Heston model misfits most, so the distance must not quietly down-weight them.

## Options

1. **Implied-volatility error everywhere.** Easiest to interpret; needs a differentiable inversion inside every training step.
2. **Vega-normalised price error in training, exact implied-volatility error for reporting.** Dividing a price error by the market vega of the quote approximates the implied-volatility error to first order. Vega is computed once per quote from market data, so no inversion and no gradient through it are needed during training.
3. **Vega-weighted implied-volatility error (equivalently, plain price error).** Matches price errors, but at-the-money and long-maturity quotes dominate and short maturities barely count.
4. **Errors weighted by the bid–ask spread.** Principled in units of market uncertainty, but adds a weighting scheme to justify and depends on reliable spreads.

## Decision

Option 2. The training loss is the mean squared price error divided by the market vega of each quote, with a floor on vega so that quotes with almost no sensitivity to volatility cannot dominate. All quotes carry equal weight; noisy quotes are removed by the cleaning filters. Reported accuracy uses the exact implied-volatility error from a proper inversion, which runs once per evaluation and needs no gradient. The classical baseline minimises the same vega-normalised objective, so networks and baseline are judged against the same target. Option 3 is rejected because it would hide the short-maturity region where the market-data term is expected to matter.

## Consequences

- Chapter 2 states the market-data term as a vega-normalised price error and the reported metric as an exact implied-volatility error.
- The value of the vega floor and the weight λ of the market-data term are fixed with task 4.4.
- Task 2.3 designates the primary metric in implied-volatility units, computed with the exact inversion.
- Task 2.4 uses this objective for the Levenberg–Marquardt baseline.
