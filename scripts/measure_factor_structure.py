"""Measure a run's factor structure for the stage-3 calibration.

    python scripts/measure_factor_structure.py --matrix M --summary S [--manifest J]
        [--factors F] [--out OUT]

Each variant's search-period returns are regressed on daily FF5 + Momentum
(`data.load_ff5_momentum`). What is recorded is structure only, as in
`measure_generator.py`: each family's mean loadings, the spread of loadings
within a family, the R^2, the residuals' volatility and their dependence
(`measure_generator.measure` on the residual matrix), and the factors' own mean
and covariance over the same dates. Nothing else is recorded: no variant's
intercept, mean return, Sharpe or p-value. Logged to the ledger (`synthetic`,
`methodology`, `calibration`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from capstone.data import load_ff5_momentum
from capstone.gate import factors_frame_digest
from capstone.runlog import log_run
from capstone.structure import MIN_FIT_OBS, factor_fits, factor_structure, search_period_only

__all__ = ["MIN_FIT_OBS", "factor_fits", "factor_structure", "main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, help="the run's manifest or rescore info, for its ids"
    )
    parser.add_argument("--factors", type=Path, help="a saved FF5 + Mom frame (default: load)")
    parser.add_argument("--out", type=Path, help="also write the structure as JSON here")
    args = parser.parse_args()

    returns = pd.read_parquet(args.matrix)
    if "date" in returns.columns:
        returns = returns.set_index("date")
    returns = search_period_only(returns.set_axis(pd.DatetimeIndex(returns.index)))
    family = pd.read_parquet(args.summary, columns=["hypothesis_id"])["hypothesis_id"]
    factors = pd.read_parquet(args.factors) if args.factors else load_ff5_momentum()

    params = {
        "matrix": args.matrix.name,
        "matrix_sha256": hashlib.sha256(args.matrix.read_bytes()).hexdigest(),
        "min_obs": MIN_FIT_OBS,
        "factors_digest": factors_frame_digest(factors),
    }
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        keys = ("run_id", "data_version", "matrix_digest", "code")
        params |= {k: manifest[k] for k in keys if k in manifest}

    structure = factor_structure(returns, family, factors)
    log_run(
        "generator-factor-structure",
        params=params,
        metrics={k: v for k, v in structure.items() if k != "factor_cov"},
        tags=["synthetic", "methodology", "calibration"],
        notes="structure only: loadings, R^2 and residual dependence; no intercept is read",
    )
    if args.out:
        args.out.write_text(json.dumps(structure, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in structure.items() if k != "factor_cov"}, indent=2))


if __name__ == "__main__":
    main()
