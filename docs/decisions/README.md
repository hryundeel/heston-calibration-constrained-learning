# Decision log

This log records decisions about the research and the thesis, and every change to the research plan. Each record captures the context, the options that were considered, what was chosen, and the consequences. Workflow and tooling choices are not recorded here; the main [README](../../README.md) simply states the current rules.

When to write a record is set out in the [README](../../README.md#recording-decisions). New records start from the [template](template.md).

| # | Decision | Status | Task |
|---|---|---|---|
| [0001](0001-research-plan-changes.md) | Fill the gaps in the original research plan | Accepted | none |
| [0002](0002-merge-introduction-and-background.md) | Merge the Introduction and Background into one chapter | Accepted | none |
| [0003](0003-architecture-set.md) | Compare an MLP, a CNN and a set encoder | Accepted | 2.1 |
| [0004](0004-fairness-and-model-sizes.md) | Match parameter counts at three model sizes | Accepted | 2.2 |
| [0005](0005-comparison-space.md) | Train on vega-normalised price errors, report implied-volatility errors | Accepted | 4.3 |
| [0006](0006-temporal-split.md) | Split in time, with both stress periods in the test set | Accepted | 2.5 |
| [0007](0007-synthetic-training-data.md) | Train on synthetic labels and bring market data in through the objective | Accepted | 1.3 |
| [0008](0008-metrics.md) | Implied-volatility RMSE on the test period is the primary metric | Accepted | 2.3 |
| [0009](0009-classical-baseline.md) | Levenberg–Marquardt from five fixed starts, on the same objective | Accepted | 2.4 |
| [0010](0010-seeds-and-noise.md) | Five seeds, and a difference counts only if it is both clear and large enough | Accepted | 2.6 |
| [0011](0011-pricing-method.md) | Price with the COS method to within 0.01 volatility points | Superseded by 0014 (truncation) | 4.1 |
| [0012](0012-objective-weighting.md) | Centre the λ grid on the value that balances the two terms | Accepted | 4.4 |
| [0013](0013-synthetic-prior.md) | Draw synthetic parameters from bounds set by training-day calibrations | Accepted | 6.2 |
| [0014](0014-cos-truncation.md) | Widen the COS interval with the fourth cumulant and price calls by parity | Accepted | 6.1 |
