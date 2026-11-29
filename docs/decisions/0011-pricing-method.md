# 0011. Price with the COS method to within 0.01 volatility points

- **Status:** Superseded by [0014](0014-cos-truncation.md) (truncation rule only)
- **Date:** 2026-11-29
- **Task:** 4.1

## Context

The pricer runs inside training, in the market-data term, and inside the classical baseline, so it must be fast, differentiable and accurate enough that pricing error never competes with the effects being measured. The 0.1-volatility-point threshold of record 0010 sets the scale: pricing error must be an order of magnitude smaller.

## Options

1. **Direct numerical integration** of Heston's formula. Accurate, but one integral per strike.
2. **Carr–Madan FFT.** Many strikes at once, but on a fixed log-strike grid that must be interpolated to the quotes.
3. **COS method** (Fang and Oosterlee 2008). Exponential convergence; the same characteristic-function values serve every strike of a maturity, at arbitrary strikes.

## Decision

Option 3, with the numerically stable characteristic function of Albrecher et al. (2007), in `float64`.

- **Truncation:** an interval centred on the first cumulant of the log-return, of half-width L = 10 standard deviations from the second cumulant.
- **Accuracy target:** the largest implied-volatility error against QuantLib's analytic Heston engine is below **0.01 volatility points** over 1,000 parameter sets drawn from the parameter bounds, at maturities from 7 to 365 days and log-moneyness from ln 0.8 to ln 1.2.
- **Number of terms N:** the smallest power of two that meets the target in that test, fixed in the code once found.

The target is checked again once the synthetic prior (record for task 6.2) replaces the placeholder bounds.

## Consequences

- Task 5.2 turns the target into a test; task 6.1 implements the pricer and sets N.
- QuantLib becomes a development dependency, used only in tests.
