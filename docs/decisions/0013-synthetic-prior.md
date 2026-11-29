# 0013. Draw synthetic parameters from bounds set by training-day calibrations

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 6.2

## Context

The synthetic prior decides which surfaces the networks see in training, and therefore which real surfaces count as out of distribution. Bounds that are too narrow leave real surfaces outside the training range; bounds that are too wide waste capacity on parameter sets the market never produces. Record 0006 forbids fitting anything to validation or test data. Calibrations to real data often violate the Feller condition 2κθ > σ².

## Options

1. **Wide fixed bounds from the literature.** No data used, but the range is arbitrary.
2. **Bounds from classical calibrations of training days,** widened by a margin.
3. **The empirical joint distribution of training-day calibrations,** as Hernandez (2017) does. Realistic, but it ties the networks to the baseline's errors and correlations.

## Decision

Option 2. Run the classical baseline (record 0009) on every training day and take, per parameter, the 1st and 99th percentiles of the calibrated values, widened by 10% of that range on each side and clipped to the admissible region (v₀, θ, σ > 0; κ > 0; −1 < ρ < 1). Parameters are drawn **uniformly and independently** within these bounds. The **Feller condition is not imposed.** Synthetic layouts are the quote positions of randomly chosen training days.

## Consequences

- The bounds are computed once, after the pricer (6.1) and the baseline (6.4) exist, and recorded in the experiment configuration and the run records. Until then the placeholder bounds in `hcl.models.base` stand.
- The accuracy check of record 0011 is repeated on these bounds.
- The networks' output mapping uses the same bounds, so every network can represent every prior parameter set.
