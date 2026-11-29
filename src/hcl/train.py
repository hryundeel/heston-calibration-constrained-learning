"""Train and evaluate one configuration per lam, writing one run record each.

    uv run python -m hcl.train --config experiments/skeleton.toml --lam 0 --lam 0.5

In the skeleton (task 3.4) the pricer and the market data are placeholders; tasks 6.1-6.3
replace them without changing this entry point.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from hcl.config import load_config
from hcl.data.placeholder import placeholder_market
from hcl.data.synthetic import synthetic_surfaces
from hcl.evaluation import evaluate, network_predictor
from hcl.pricing import placeholder
from hcl.runs import RunStore, new_record
from hcl.training import train


def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--lam", action="append", type=float, help="overrides lam; repeatable")
    parser.add_argument("--runs-dir", default=Path("runs"), type=Path)
    parser.add_argument("--days-per-period", default=20, type=int)
    args = parser.parse_args(argv)

    base = load_config(args.config)
    store = RunStore(args.runs_dir)
    pricer = placeholder.price
    data_generator = torch.Generator().manual_seed(base.seed)
    market = placeholder_market(
        base.periods, args.days_per_period, base.prior, pricer, data_generator
    )
    held_out_synthetic = synthetic_surfaces(
        args.days_per_period, base.prior, pricer, data_generator
    )

    run_ids = []
    for lam in args.lam if args.lam is not None else [base.lam]:
        config = replace(base, lam=lam)
        record = new_record(config)
        result = train(
            config,
            synthetic=lambda n, g, c=config: synthetic_surfaces(n, c.prior, pricer, g),
            market=market["train"],
            pricer=pricer,
        )
        predict = network_predictor(result.model)
        metrics = {f"test_{k}": v for k, v in evaluate(predict, market["test"], pricer).items()}
        metrics |= {
            f"synthetic_{k}": v for k, v in evaluate(predict, held_out_synthetic, pricer).items()
        }
        metrics["final_parameter_loss"] = result.final_parameter_loss
        if result.final_market_loss is not None:
            metrics["final_market_loss"] = result.final_market_loss
        checkpoint = store.path(record.run_id).with_name("model.pt")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.model.state_dict(), checkpoint)
        record.finish(metrics, checkpoint=str(checkpoint))
        store.save(record)
        kind = "reportable" if record.reportable else "exploratory"
        print(f"{record.run_id} ({kind}): test IV RMSE {metrics['test_iv_rmse']:.4f}")
        run_ids.append(record.run_id)
    return run_ids


if __name__ == "__main__":
    main()
