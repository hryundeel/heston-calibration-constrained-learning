# Failure catalogue

What could be silently wrong in this project yet still produce plausible numbers. Every entry maps to a test that would catch it or to an accepted risk with its reason (task 5.5 checks the mapping is complete). Test names refer to `tests/`; entries marked *planned* name the task that adds the test.

Each entry gives the failure, why it would look plausible, and how it is caught.

## Pricing

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| P1 | The characteristic function jumps to another branch of the complex logarithm at long maturities | Prices stay positive and smooth for most inputs; only some long-dated prices are wrong | `test_agrees_with_quantlib_to_a_hundredth_of_a_volatility_point` (up to 365 days), `test_characteristic_function_is_a_martingale_characteristic_function` |
| P2 | The COS truncation interval is too narrow, cutting off tail mass | Near-the-money prices stay accurate; only wing prices are biased | `test_agrees_with_quantlib_to_a_hundredth_of_a_volatility_point` (log-moneyness ln 0.8 to ln 1.2); record 0014 |
| P3 | Too few cosine terms | Errors are small and smooth, so they look like model misfit | `test_agrees_with_quantlib_to_a_hundredth_of_a_volatility_point`, `test_number_of_terms_is_a_power_of_two` |
| P4 | Pricing in `float32` instead of `float64` | Prices agree to several digits; implied volatilities of cheap options drift | `test_prices_are_float64_with_one_price_per_quote`, and the QuantLib comparison down to one-tick quotes |
| P5 | Gradients of prices with respect to parameters are wrong (for example a detached tensor) | Training still reduces the loss through other paths | `test_gradients_match_finite_differences`; `test_black_vega_matches_autograd` for Black |
| P6 | Calls and puts swapped, or put prices off by the parity term | Out-of-the-money selection hides half the quotes | `test_black_satisfies_put_call_parity`, `test_put_call_parity_holds` |
| P7 | Implied-volatility inversion returns a bound instead of failing on prices with no solution | A wall of identical volatilities looks like a flat wing | `test_implied_vol_inverts_black_exactly`; cleaning drops volatilities outside the range (`test_cleaning_recovers_forward_discount_and_smile`) |

## Market data

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| D1 | The forward or discount factor is wrong, for example assuming no dividends | Surfaces keep their shape; the skew is shifted and puts and calls disagree | `test_cleaning_recovers_forward_discount_and_smile` (recovers a known F and D) |
| D2 | Rows dated on days the exchange was closed are kept | They look like ordinary days with slightly stale quotes | `test_closed_exchange_days_are_dropped` |
| D3 | Times in days used where years are expected, or the reverse | Prices are still positive; volatilities come out scaled by √365 | `test_cleaning_recovers_forward_discount_and_smile` (exact smile recovery) |
| D4 | Provider implied volatilities used instead of our own | They look reasonable but rest on unknown rates and dividends | By construction: the canonical table has no volatility column (`test_canonical_validation_rejects_bad_tables`) |
| D5 | Zero bids or very wide quotes enter the surface | A few noisy points look like a jagged wing | `test_short_maturities_and_bad_quotes_are_filtered` |
| D6 | A new data source maps columns wrongly | The pipeline runs and produces surfaces | `test_canonical_validation_rejects_bad_tables`, `test_optionsdx_adapter_produces_the_canonical_table`, `test_a_new_source_needs_only_an_adapter` |
| D7 | Interpolated grid cells are treated as observations in the loss | The network fits interpolation artefacts and the loss looks low | By construction: the market-data term reads `loss_quotes` drawn from observed quotes (`make_batch`); `test_market_loss_is_zero_when_prices_match_and_uses_the_vega_floor` |
| D8 | The standard monthly options settle on the opening price, not the close | Times to expiry are off by a few hours | Accepted risk: negligible at the 7-day minimum maturity (`docs/data-format.md`) |

## Split and leakage

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| L1 | Test or validation dates appear in training batches | Test accuracy looks excellent | `test_split.py` (all seven tests); the training loop reads only the training list (`test_lam_zero_never_touches_market_data` shows market access is controlled) |
| L2 | Quote layouts of test days are used for synthetic surfaces | Synthetic and test inputs look alike, flattering the parameter-only objective | 6.2 synthetic generator test *(planned)* |
| L3 | Prior bounds or normalisation fitted on test-period data | Everything stays in range on test surfaces | 6.2 prior test: bounds computed from training dates only *(planned)* |
| L4 | λ or other settings chosen by looking at test results | Results look strong and consistent | Accepted risk, controlled by procedure: record 0012 selects on validation only; run records show which periods each run evaluated |

## Models and training

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| M1 | Families differ in size more than intended | Every family trains fine | `test_parameter_count_matches_the_record`, `test_families_are_matched_within_three_percent` |
| M2 | A model reads the other representation, or both | Results look fine but the comparison is not what it claims | `test_each_family_reads_only_its_own_representation` |
| M3 | Padding leaks into the set encoder | Small, day-dependent biases | `test_set_encoder_ignores_padding`, `test_set_encoder_ignores_quote_order` |
| M4 | Predicted parameters saturate at their bounds | Prices stay valid; parameters pile up at the edges | `test_bounds_hold_even_for_extreme_raw_outputs`; Chapter 3 reports parameter distributions *(planned with 7.1)* |
| M5 | The parameter-only objective secretly uses market data | The two objectives look closer than they are | `test_lam_zero_never_touches_market_data` |
| M6 | The two objectives differ in anything but λ | One objective "wins" because of another setting | `test_command_line_writes_one_record_per_lam` (configs differ only in λ) |
| M7 | Some layers receive no gradient | Training still converges, more slowly | `test_gradients_reach_every_trainable_parameter` |
| M8 | Runs are not reproducible from their seed | Results shift between reruns | `test_same_seed_gives_the_same_model` |
| M9 | The vega floor is not applied, so a few low-vega quotes dominate | The loss is noisy but still falls | `test_market_loss_is_zero_when_prices_match_and_uses_the_vega_floor` |

## Baseline and evaluation

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| E1 | The baseline minimises a different objective from the networks | Both look accurate, but are judged against different targets | 6.4 baseline test *(planned)* |
| E2 | The baseline stops at a poor local minimum | Its errors look like model misfit | 5.3 round trip: the baseline recovers synthetic parameters *(planned)*; five starts (record 0009) |
| E3 | Networks and baseline are evaluated by different code | Small systematic differences | By construction: `evaluate` takes any predictor (`test_every_family_trains_and_evaluates_with_the_market_term`) |
| E4 | A trained network cannot recover parameters even on synthetic data | Market errors look like the model's fault | 5.3 round trip for networks *(planned)* |

## Traceability

| ID | Failure | Why it would look plausible | Caught by |
|---|---|---|---|
| T1 | A number in the thesis comes from an exploratory run | The number is right but not reproducible from `main` | `test_dirty_tree_is_not_reportable`, `test_other_branch_is_not_reportable`, `test_exploratory_runs_are_marked` |
| T2 | Reportable runs before the protocol is frozen | Results are produced before the rules were fixed | `test_clean_main_before_preregistration_is_not_reportable` |
| T3 | A record loses part of its configuration | The run cannot be repeated exactly | `test_record_round_trips_through_the_store`, `test_config_survives_a_dict_round_trip` |
| T4 | The cleaned data were built from different raw files or settings | The data look the same | `build.json` stores raw-file SHA-256s and the cleaning config (`test_a_new_source_needs_only_an_adapter`) |
