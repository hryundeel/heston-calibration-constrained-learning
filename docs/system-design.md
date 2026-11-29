# System design

> **Status: approved 2026-11-29 (task 3.1).** This document is the reference for tasks 3.2–3.4, the Phase 5 tests and the Phase 6 components. Research decisions are recorded in [`decisions/`](decisions/); this document only turns them into code structure.

## 1. What the design has to guarantee

These requirements come from the plan and from decision records 0003–0005.

1. **One procedure, two objectives.** Parameter-only and combined training are the same code with a different value of `lam` (λ). There is no separate code path for either objective (task 3.1, record 0005).
2. **One interface, three architectures.** The MLP, CNN and set encoder are interchangeable behind a single model interface. The training loop, losses, baseline and evaluation never branch on the architecture (task 3.2, record 0003).
3. **Every number is traceable.** Each run records the commit, a clean-tree check, the full configuration and the seed, and every reported metric can be traced back to a run record (task 3.3, README "Reportable results").
4. **Tested before implemented.** Each module has a small public surface that Phase 5 tests can target before the module exists (README "Checkpoints").
5. **Cheap to run.** The models are tiny (about 6.7k to 100k parameters), so the whole grid must run on a laptop. Nothing assumes a GPU.

## 2. Package layout

All code lives in one package, `src/hcl/` ("Heston constrained learning"), installed into the uv environment. Run configurations and analysis scripts live in `experiments/`. Data and run outputs stay out of git.

```
src/hcl/
  pricing/         Heston characteristic function, COS pricer, Black formulas
    heston.py        characteristic_function(u, T, params)
    cos.py           price(params, quotes) -> prices          (differentiable, batched)
    black.py         black_price, black_vega, implied_vol      (exact inversion, no gradient)
  data/            from raw files to cleaned quotes, and synthetic surfaces
    optionsdx.py     read raw optionsDX files
    clean.py         forward and discount from put–call parity, OTM selection, IV, vega, filters
    store.py         one parquet file of cleaned quotes per trading day
    split.py         temporal split by configured periods
    synthetic.py     prior over parameters, pricing at a real day's quote layout
  surfaces/        the two input representations and batching
    quotes.py        QuoteSet: one day's quotes as tensors
    grid.py          to_grid(QuoteSet) -> GridSurface (11 x 8 values and flags)
    batch.py         SurfaceBatch: padded sets plus masks, and grids
  models/          the three architecture families behind one interface
    base.py          Calibrator interface, bounded output mapping, parameter bounds
    mlp.py  cnn.py  set_encoder.py
    sizes.py         configurations from record 0004, with a parameter-count check
  training/        the single training procedure
    losses.py        parameter_loss, market_loss (vega-normalised, record 0005)
    loop.py          train(config) -> trained model and run record
  baseline/        classical calibration
    lm.py            Levenberg–Marquardt on the same objective as market_loss
  evaluation/      metrics on the test period
    metrics.py       iv_rmse (exact inversion), parameter error, stability, timing
  runs/            traceability (task 3.3)
    record.py        RunRecord: commit, clean tree, config, seed, metrics
    store.py         one JSON file per run plus an index
  config.py        RunConfig, loaded from TOML
experiments/       run configurations (TOML) and analysis scripts
data/              raw and cleaned market data (ignored by git, anchored as /data/)
runs/              run records and checkpoints (ignored by git, anchored as /runs/)
```

## 3. How the modules depend on each other

Dependencies point one way only. `pricing` knows nothing about networks, and `models` knows nothing about pricing.

```mermaid
flowchart LR
  pricing --> data
  pricing --> training
  pricing --> baseline
  pricing --> evaluation
  data --> surfaces
  surfaces --> models
  surfaces --> training
  models --> training
  config --> training
  training --> runs
  baseline --> evaluation
  evaluation --> runs
```

## 4. Data flow

```mermaid
flowchart TB
  raw[optionsDX files] --> clean[clean.py: forward, discount, OTM, IV, vega]
  clean --> store[(parquet per day)]
  store --> split[split.py: train / val / test periods]
  split -->|training days| mkt[market QuoteSets]
  split -->|test days| test[test QuoteSets]
  store -->|quote layouts| syn[synthetic.py: prior + pricer at a real layout]
  syn --> synq[synthetic QuoteSets + true parameters]
  synq --> batch[SurfaceBatch: grid or padded set]
  mkt --> batch
  batch --> model[Calibrator]
  model --> loss[parameter_loss + lam * market_loss]
  test --> eval[evaluation: networks and LM baseline]
```

## 5. Interfaces

These signatures are what the Phase 5 tests are written against. Shapes use `B` for batch size and `Q` for the number of quotes.

### Pricing

```python
@dataclass(frozen=True)
class HestonParams:          # each field a tensor of shape (B,)
    v0: Tensor; kappa: Tensor; theta: Tensor; sigma: Tensor; rho: Tensor

def price(params: HestonParams, k: Tensor, T: Tensor, F: Tensor, D: Tensor,
          is_call: Tensor, n_terms: int, width: float) -> Tensor:     # (B, Q)
    """COS price of each quote under each parameter set. Differentiable in params."""

def black_vega(k, T, F, D, iv) -> Tensor
def implied_vol(price, k, T, F, D, is_call) -> Tensor   # exact; evaluation only
```

The pricer runs in `float64`, and networks run in `float32`. The cast happens once, at the boundary between `models` and `training`.

### Surfaces

```python
@dataclass(frozen=True)
class QuoteSet:  # one surface; tensors of shape (Q,)
    k: Tensor
    T: Tensor
    iv: Tensor
    price: Tensor
    vega: Tensor
    F: Tensor
    D: Tensor
    is_call: Tensor
    date: date | None  # None for synthetic surfaces
    params: HestonParams | None  # true parameters, synthetic only


@dataclass(frozen=True)
class SurfaceBatch:
    grid: Tensor  # (B, 4, 11, 8): iv, missing flag, k, T   (MLP and CNN)
    quotes: Tensor  # (B, Qmax, 3): k, T, iv, zero-padded   (set encoder)
    quote_mask: Tensor  # (B, Qmax), True where a quote is real
    loss_quotes: QuoteSet  # the subsample the market-data term is evaluated on
    params: HestonParams | None
```

Every batch carries both representations. A model reads the one it needs, so the training loop never asks which architecture it is training.

### Models

```python
class Calibrator(nn.Module):
    def forward(self, batch: SurfaceBatch) -> HestonParams:
        """Returns parameters already mapped into the bounds (Eq. 2.4)."""

def build(family: Literal["mlp", "cnn", "set"], size: Literal["s", "m", "l"]) -> Calibrator
```

The bounded output mapping is shared code in `base.py`, so every family ends in the same layer. `sizes.py` holds the configurations of record 0004, and a test asserts that each family's parameter count is within 3% of its size's target.

### Training

```python
def parameter_loss(pred: HestonParams, true: HestonParams, bounds) -> Tensor   # Eq. 2.5
def market_loss(pred: HestonParams, q: QuoteSet, vega_floor: float) -> Tensor   # Eq. 2.7

def train(config: RunConfig) -> tuple[Calibrator, RunRecord]:
    """Each step: a synthetic batch always; a market batch only if config.lam > 0.
    loss = parameter_loss + config.lam * market_loss."""
```

`lam == 0` skips drawing the market batch entirely. That is the only place λ changes behaviour, and a test checks that with `lam = 0` no market data is ever loaded.

### Baseline and evaluation

```python
def calibrate_lm(q: QuoteSet, start: HestonParams, vega_floor: float) -> HestonParams
def evaluate(predict: Callable[[QuoteSet], HestonParams], test: list[QuoteSet]) -> Metrics
```

`evaluate` takes any function from a surface to parameters, so a trained network and the LM baseline go through exactly the same metric code.

### Configuration and run records

```python
@dataclass(frozen=True)
class RunConfig:
    family: str
    size: str
    lam: float
    seed: int
    steps: int
    batch_size: int
    lr: float
    quotes_per_surface: int
    vega_floor: float
    periods: Periods  # train / val / test date ranges
    prior: PriorConfig  # parameter bounds and distribution


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    commit: str
    clean_tree: bool
    config: RunConfig
    started: datetime
    finished: datetime
    metrics: dict[str, float]
    checkpoint: str
```

Before a run starts, the record is marked reportable only if the working tree is clean, `HEAD` is on `main` and the `phase-2` tag exists. Otherwise it marks the record `exploratory`, matching the README rules on reportable results and on runs before the protocol is frozen.

## 6. Where the Phase 5 tests attach

| Test task | Module | What the test fixes |
|---|---|---|
| 5.2 pricer and derivatives | `pricing` | COS prices against QuantLib and published reference values; put–call parity; no NaN at long maturities; autograd gradients against finite differences; exact `implied_vol` round trip |
| 5.3 round trip | `pricing`, `baseline`, `models` | parameters → surface → LM recovers the parameters; a trained network recovers synthetic parameters within tolerance |
| 5.4 clean split | `data.split` | no test-period date, and no date within a buffer of the test period, appears in training batches |
| 5.5 catalogue mapping | all | each entry of `docs/failure-catalogue.md` maps to a test or an accepted risk |

Phase 3 adds its own tests alongside the code: the λ switch, parameter counts, batch shapes, and the run-record clean-tree check.

## 7. Skeleton on placeholders (task 3.4)

The skeleton runs the whole pipeline end to end before any real component exists:

- **Pricer:** a placeholder with the real `price` signature, using Black's formula with a flat volatility derived from the parameters. It is replaced by COS in 6.1.
- **Data:** a handful of synthetic "market" days generated on the fly, with the real `QuoteSet` layout.
- **Models:** the three real families at the smallest size, because they are cheap.
- **Run:** `uv run python -m hcl.train --config experiments/skeleton.toml` trains for a few steps with `lam = 0` and `lam > 0`, evaluates, and writes two run records.

The phase-3 checkpoint ("the objective variant is a single switch") is then demonstrated by those two records differing only in `lam`.

## 8. Choices made

| # | Choice | Recommendation | Alternatives and why not |
|---|---|---|---|
| C1 | Framework | **PyTorch**: autograd through the pricer, the earlier project's pricer was PyTorch, and it is mature on macOS | JAX: elegant for batched pricing, but a new toolchain under a short timeline |
| C2 | Device | **CPU everywhere.** The models are tiny, and Apple's MPS backend has no `float64`, which the pricer needs | MPS for networks only: adds device transfers for little gain at these sizes |
| C3 | Configuration format | **TOML** read with the standard library (`tomllib`), one file per run or grid | YAML or Hydra: an extra dependency and more machinery than the 90 runs of the grid need |
| C4 | Run records | **One JSON file per run plus a CSV index** in `/runs/`, written by `hcl.runs` | MLflow or Weights & Biases: a service to run or an account, and harder to cite from the thesis |
| C5 | Market data storage | **One parquet file of cleaned quotes per trading day** in `/data/cleaned/` | One big file: slower to subset by period and harder to inspect |
| C6 | LM baseline | **SciPy `least_squares`** (Levenberg–Marquardt or trust-region) with the Jacobian from PyTorch autograd | A hand-written LM: more code to test for no gain |
| C7 | Set batching | **Pad to the longest set in the batch, with a mask**; the input uses all quotes of the day | Subsample the input to a fixed size: discards data and adds another hyperparameter |
| C8 | Package name | **`hcl`** | Any other short name; it appears only in imports |

C1–C8, the layout and the interfaces were approved together. Later changes follow the README: interface changes are routine and go in the PR description, while anything that changes what the experiment measures needs a decision record.
