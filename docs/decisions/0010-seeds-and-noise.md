# 0010. Five seeds, and a difference counts only if it is both clear and large enough

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.6

## Context

Neural network results vary with the random seed. A comparison between configurations must say whether a difference is larger than this run-to-run variation, and whether it is large enough to matter. The grid has 3 architectures × 3 sizes × 2 objectives, and each run takes minutes on a laptop.

## Options

1. **Three seeds.** Cheapest, but the spread is poorly estimated.
2. **Five seeds.** 90 runs for the main grid; enough to estimate a spread.
3. **Ten seeds.** Tighter intervals at twice the cost.

For the threshold: a statistical test alone can declare tiny differences real; a fixed size alone ignores noise.

## Decision

**Five seeds** per configuration, seeds 0 to 4. A difference in the primary metric between two configurations is reported as real only if both hold:

1. the bootstrap 95% interval of the difference in mean primary metric (10,000 resamples of the seeds of each configuration) excludes zero; and
2. the difference is at least **0.1 volatility points**.

The interaction (whether the market-data term changes which architecture wins) uses the same rule on the difference of differences. The comparisons that support the thesis's claims are fixed in advance: the objective's effect for each architecture and size, the ranking of architectures within each objective and size, and the interaction. All others are reported as exploratory.

## Consequences

- Every comparison in Chapter 3 shows the seed spread and states which of the two conditions it meets.
- Chapter 2 states the seed count and the threshold.
