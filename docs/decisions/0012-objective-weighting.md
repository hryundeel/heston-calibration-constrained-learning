# 0012. Centre the λ grid on the value that balances the two terms

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 4.4

## Context

The combined objective is L = L_param + λ L_market. The two terms have different units: squared parameter errors scaled to the prior bounds, and squared vega-normalised price errors, approximately squared volatility errors. A fixed grid of λ values would therefore be arbitrary, and could leave one term negligible. The conclusion must also be shown not to hinge on the chosen value. The market-data term needs a floor on vega, so that quotes with almost no sensitivity to volatility cannot dominate it.

## Options

1. **A fixed grid such as {0.1, 1, 10}.** Simple, but meaningless while the terms' scales are unknown.
2. **A grid centred on the balancing value λ₀**, measured once on training data, so that both terms carry equal weight at the centre.
3. **Learned or adaptive weighting** (for example uncertainty weighting). Removes the choice, but adds a mechanism whose own effect would need separating from the market-data term's.

## Decision

Option 2.

- **Balancing value:** train the main-size MLP with λ = 0 and seed 0, then compute λ₀ = mean L_param / mean L_market of that model over training batches. Only training data are used. λ₀ is computed once and fixed for every architecture and size.
- **Selection:** for each architecture and size, λ is chosen on the validation period, with seed 0, from λ₀ × {0.1, 1, 10}, by the primary metric. Every family gets the same three trials.
- **Sensitivity analysis** (task 7.3): at the main size, all three architectures, five seeds, λ₀ × {0.01, 0.1, 1, 10, 100}. The conclusion holds if the ranking of architectures and the sign of the objective's effect stay the same across the middle three values.
- **Vega floor:** ν_min = 10 index points per unit of volatility. With a tick of 0.05, a one-tick price error then never counts as more than 0.5 volatility points.

## Consequences

- `RunConfig.vega_floor` defaults to 10; λ₀ and the selected λ values are recorded in the experiment configuration.
- Chapter 2 states the procedure; Chapter 3 reports λ₀, the selected values and the sensitivity analysis.
