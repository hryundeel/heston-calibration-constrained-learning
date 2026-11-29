# 0004. Match parameter counts at three model sizes

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 2.2

## Context

The research question compares architectures and objectives at equal model size. Fairness between architectures can mean equal parameter count, equal compute, or equal tuning effort, and each supports a different claim. A single size leaves open whether the ranking depends on capacity; inductive biases such as the CNN's locality usually matter most when capacity is small. The only published size for a network on this kind of input: Horvath, Muguruza and Tomas (2021, §3.2.1) use an MLP with 4 hidden layers of 30 units, 6,808 parameters, for the map from parameters to an 11 × 8 implied-volatility grid.

## Options

1. **One size, equal parameters.** Simplest, but the result may be specific to that size.
2. **A ladder of sizes, equal parameters at each.** Shows whether the ranking and the effect of the objective hold across capacity, at the cost of more runs.
3. **Equal compute or equal wall-clock time.** Depends on hardware and implementation, which makes it hard to reproduce and hard to interpret.

## Decision

Option 2: three sizes, four times apart, with the three families matched within ±3% at each size. The bottom size is the scale shown to suffice for this grid; the top size stays small relative to the roughly 2,500 real training days used by the market-data term. Every family also gets the same number of training steps and the same learning-rate search.

| Size | MLP (hidden width, 3 layers) | CNN (channels; head) | Set encoder (width) |
|---|---|---|---|
| about 6.7k | 28 → 6,725 | 12, 20, 20; 24 → 6,873 | 39 → 6,557 |
| about 25k (main) | 75 → 25,055 | 24, 40, 40; 48 → 26,221 | 78 → 25,277 |
| about 100k | 185 → 102,495 | 48, 80, 80; 96 → 102,357 | 157 → 100,485 |

Counts assume the 11 × 8 grid and five outputs; if the grid changes, the widths are re-solved to the same budgets.

## Consequences

- The comparison claims equal capacity and equal tuning effort, not equal compute. The thesis states this in Chapter 2.
- Task 6.7 becomes 3 architectures × 3 sizes × 2 objectives × N seeds. The README is updated in the same PR.
- The weighting sensitivity (7.3) and the cause analysis (7.4) run at the main size only.
