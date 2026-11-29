# 0003. Compare an MLP, a CNN and a set encoder

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.1

## Context

The experiment crosses three architecture families with two objectives (README, task 6.7). The families should differ in what they assume about the input, so that "choosing a better architecture" means something, and all of them must produce the same output so the two objectives apply to each without change. The market data are end-of-day SPX quotes: one surface per trading day, with strikes and maturities that change from day to day. The market-data term is computed at the observed quotes.

## Options

1. **MLP, CNN and a Transformer on the grid.** A Transformer on an 11 × 8 grid adds little beyond the CNN at these sizes, and it needs the same interpolated grid.
2. **MLP, CNN and a semi-amortized network** (a network followed by unrolled gradient steps through the pricer). It puts domain knowledge into the architecture itself, but it blurs the speed comparison with the classical optimizer and is the most work to build.
3. **MLP, CNN and a set encoder.** The set encoder reads the day's quotes directly as an unordered set of (log-moneyness, maturity, implied volatility) points.

## Decision

Option 3. The three families make three different assumptions about the input: none (MLP on the flattened grid), local structure on a grid (CNN), and an unordered set of quotes (set encoder, after Deep Sets). The set encoder is the only family whose input is exactly the set of points at which the market-data term is evaluated, so it gives the question of whether the objective changes which architecture wins a concrete mechanism to test. It runs in time linear in the number of quotes and works with end-of-day data.

| Family | Input | Output |
|---|---|---|
| MLP | 11 × 8 grid of implied volatilities and an observed flag per cell, flattened (176 numbers) | five Heston parameters, each mapped into fixed bounds |
| CNN | the same grid as a 4-channel image: volatility, observed flag, log-moneyness and maturity of each cell; global average pooling | same |
| Set encoder | the day's quotes as (log-moneyness, maturity, implied volatility) triples; a shared per-quote network, mean and max pooling, then a head | same |

## Consequences

- The parameter loss and the market-data term are identical for all three families. The market-data term is computed at the observed quotes, not on the grid.
- Synthetic surfaces are priced at the quote positions of randomly chosen real days and go through the same preprocessing as market surfaces.
- In this thesis an "architecture family" means the network together with the input representation it reads. The thesis says so where it introduces the families (Chapter 2) and in the threats to validity.
- Sizes and fairness are fixed in [0004](0004-fairness-and-model-sizes.md).
