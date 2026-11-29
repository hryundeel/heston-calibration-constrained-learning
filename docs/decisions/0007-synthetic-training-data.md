# 0007. Train on synthetic labels and bring market data in through the objective

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** 1.3

## Context

A direct calibrator learns from pairs of surfaces and parameters. Real surfaces carry no true parameters, so the pairs must come from somewhere else. The choice decides what the network can learn and which errors it inherits. The Heston model does not reproduce SPX surfaces exactly (Chapter 1, Section "Where the Heston model falls short").

## Options

1. **Synthetic surfaces from the model**, with known parameters. Unlimited and exactly labelled, but every training surface is an exact Heston surface, which real surfaces are not. This is the setting of simulation-based inference (Cranmer, Brehmer and Louppe 2020), whose known weakness is a misspecified simulator (Schmitt et al. 2023).
2. **Market surfaces labelled by classical calibration.** Real inputs, but the labels inherit the optimizer's errors and its non-uniqueness (Guillaume and Schoutens 2012). The network would learn to imitate the very baseline it is compared with, and the roughly 2,200 training days are few and nearly identical from one day to the next.
3. **Market surfaces without labels**, trained only through the pricer. Real inputs and no borrowed errors, but with only a few thousand nearly identical surfaces and no prior to pin down non-identifiable parameter combinations, the parameters are poorly determined. It also leaves no ground truth for the round-trip test (task 5.3).

## Decision

Option 1 for the labels, combined with option 3's signal as a second training term: the parameter loss on synthetic surfaces, plus the market-data term on unlabelled training-period surfaces when λ > 0. Synthetic labels provide identifiability and ground truth. The market-data term addresses the gap between synthetic and real inputs without borrowing an optimizer's answers. Option 2 is rejected because it would make the comparison with the classical baseline circular.

## Consequences

- Chapter 1 (Section "Neural calibration") summarises this choice; the market-data term is specified in Chapter 2.
- Synthetic surfaces are priced at the quote positions of training days only (record 0006, rule 2).
- The round-trip test (5.3) uses synthetic parameters as ground truth.
