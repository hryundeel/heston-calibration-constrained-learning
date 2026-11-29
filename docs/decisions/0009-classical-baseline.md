# 0009. Levenberg–Marquardt from five fixed starts, on the same objective

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.4

## Context

The networks are compared with a classical calibration of every test surface, on accuracy and speed. The baseline must be competent, or the comparison flatters the networks, and it must not get tuning the networks do not, or the comparison flatters the baseline. Calibration is ill-posed, so results depend on the starting point (Guillaume and Schoutens 2012).

## Options

1. **One start from the centre of the prior.** Cheap, but vulnerable to local minima.
2. **Warm start from the previous day's solution.** Realistic for a desk, but it chains one day's errors into the next, and it gives the baseline an unfair advantage on the stability metric.
3. **Several fixed starts, best result kept.** Robust to local minima, reproducible, and no information from other days.
4. **A global optimizer** such as differential evolution. More robust still, but far slower, and the speed comparison would then be against an unusually slow baseline.

## Decision

Option 3. The baseline minimises the same vega-normalised objective as the market-data term (record 0005) with SciPy's Levenberg–Marquardt (`least_squares`, `method="lm"`), on unbounded variables mapped into the prior bounds by the same sigmoid mapping as the networks' output, so no constrained solver is needed. The Jacobian comes from automatic differentiation through the pricer.

- **Starts:** five fixed points in scaled parameter space: the centre (0.5 in every coordinate) and four spread-out points (0.25 and 0.75 in alternating patterns). The best final objective is kept.
- **Stopping:** `ftol = xtol = gtol = 1e-10`, at most 200 function evaluations per start.
- **Tuning allowance:** none beyond these fixed settings, which are chosen before any test result and not changed afterwards.
- **Timing:** reported both for all five starts (the accuracy reported) and for a single start.

## Consequences

- `hcl.baseline.lm.calibrate_lm` implements exactly this, and the round-trip test (5.3) checks it recovers synthetic parameters.
- Chapter 2 states the settings; Chapter 3 reports both timings.
