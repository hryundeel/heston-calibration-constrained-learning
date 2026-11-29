# 0014. Widen the COS interval with the fourth cumulant and price calls by parity

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 6.1 (amends 4.1)
- **Supersedes:** the truncation rule of [0011](0011-pricing-method.md); its method, accuracy target and choice of N stand.

## Context

Record 0011 fixed the COS method with an interval of half-width L = 10 standard deviations from the second cumulant, pricing each quote's own side directly. Implementing it against the task 5.2 tests showed that this rule cannot meet the 0.01-volatility-point target over the parameter bounds. The worst error stays at 1.1 volatility points however many terms are used, and 34 of 1,000 parameter sets fail. Heston's log-return distribution has heavy tails when the volatility of variance is large, so ten standard deviations do not capture them. Calls, whose payoff grows exponentially, amplify the truncation error, and widening the interval instead makes them numerically unstable. QuantLib's analytic, Gauss–Laguerre and COS engines agree with each other on the failing cases, so the error was ours.

## Options

All measured on the 1,000 parameter sets of the 5.2 accuracy test (worst error, and sets above 0.01 volatility points):

1. **Keep the c₂ interval, widen L to 16.** Needs 2,048 terms, still leaves one set failing (0.05 volatility points), and wider intervals destabilise calls further.
2. **Interval from c₂ + √c₄, quotes priced directly.** Calls blow up (worst errors above 2 volatility points even with 2,048 terms).
3. **Interval from c₂ + √c₄, puts priced by the series and calls by put–call parity,** as Fang and Oosterlee (2008) recommend. With L = 10: 0.098 volatility points at 512 terms, **0.0077 at 1,024**, 0.0009 at 2,048, and no failing set from 1,024 terms.

## Decision

Option 3 with L = 10 and N = 1,024, the smallest power of two that meets the target, as record 0011 prescribes. The interval for each quote is centred on the first cumulant and has half-width L √(c₂ + √c₄). The cumulants come from finite differences of the log characteristic function, so no long closed-form expression can hide an error. Put prices are floored at their no-arbitrage bound max(0, D(K − F)). In the most extreme corners of the bounds the series can dip up to 0.16 index points below it, far below one tick of option value.

## Consequences

- `hcl.pricing.cos` implements this; `tests/test_pricer.py` passes, including the accuracy test.
- The thesis (Chapter 2, pricing) states the c₄-widened interval and that calls follow from puts by parity.
- The margin at N = 1,024 is modest (0.0077 against 0.01), so the accuracy test is repeated on the final prior of record 0013. If it fails there, N doubles to 2,048.
