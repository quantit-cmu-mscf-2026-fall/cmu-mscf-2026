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
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from capstone.data import FF5_MOMENTUM_REGRESSORS, load_ff5_momentum
from capstone.gate import factors_frame_digest
from capstone.runlog import log_run

MIN_OBS = 252


def _load_measure_generator():
    path = Path(__file__).resolve().parent / "measure_generator.py"
    spec = importlib.util.spec_from_file_location("measure_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def factor_fits(returns: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per variant, loadings and R^2 (rows: variants), and the residual matrix.

    Each column is fitted on its own dates with returns and a complete factor
    row; a column with fewer than `MIN_OBS` such dates, or constant on them (a
    variant that never trades), is left out of both.
    """
    x_all = factors[FF5_MOMENTUM_REGRESSORS].reindex(returns.index)
    complete = x_all.notna().all(axis=1)
    fits, residuals = {}, {}
    for name in returns.columns:
        y = returns[name].where(complete).dropna()
        if len(y) < MIN_OBS or y.nunique() < 2:
            continue
        x = np.column_stack([np.ones(len(y)), x_all.loc[y.index].to_numpy(dtype=float)])
        coef, *_ = np.linalg.lstsq(x, y.to_numpy(dtype=float), rcond=None)
        resid = y.to_numpy(dtype=float) - x @ coef
        total = y.to_numpy(dtype=float) - y.mean()
        fits[name] = {
            **dict(zip(FF5_MOMENTUM_REGRESSORS, coef[1:], strict=True)),
            "r2": 1.0 - float(resid @ resid) / float(total @ total),
            "resid_vol": float(resid.std(ddof=x.shape[1])),
        }
        residuals[name] = pd.Series(resid, index=y.index)
    return pd.DataFrame(fits).T, pd.DataFrame(residuals).reindex(returns.index)


def factor_structure(returns: pd.DataFrame, family: pd.Series, factors: pd.DataFrame) -> dict:
    fits, residuals = factor_fits(returns, factors)
    fam = family.reindex(fits.index)
    loadings = fits[FF5_MOMENTUM_REGRESSORS]
    family_loadings = loadings.groupby(fam).mean()
    within_std = (loadings - family_loadings.loc[fam].set_axis(loadings.index)).std()
    dates = residuals.dropna(how="all").index
    x = factors[FF5_MOMENTUM_REGRESSORS].reindex(dates).dropna()
    residual_structure = _load_measure_generator().measure(residuals, fam)
    return {
        "n_variants_fitted": int(len(fits)),
        "n_variants_dropped": int(returns.shape[1] - len(fits)),
        "factors": FF5_MOMENTUM_REGRESSORS,
        "family_loadings": {str(k): v for k, v in family_loadings.round(6).T.to_dict().items()},
        "within_family_loading_std": within_std.round(6).to_dict(),
        "r2_median": float(fits["r2"].median()),
        "r2_quartiles": [float(fits["r2"].quantile(q)) for q in (0.25, 0.75)],
        "resid_vol_median": float(fits["resid_vol"].median()),
        "factor_mean": x.mean().round(8).to_dict(),
        "factor_cov": x.cov().round(10).to_numpy().tolist(),
        "factor_dates": [str(x.index.min().date()), str(x.index.max().date())],
        "residual_structure": residual_structure,
    }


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

    mg = _load_measure_generator()
    returns = pd.read_parquet(args.matrix)
    if "date" in returns.columns:
        returns = returns.set_index("date")
    returns = mg.search_period_only(returns.set_axis(pd.DatetimeIndex(returns.index)))
    family = pd.read_parquet(args.summary, columns=["hypothesis_id"])["hypothesis_id"]
    factors = pd.read_parquet(args.factors) if args.factors else load_ff5_momentum()

    params = {
        "matrix": args.matrix.name,
        "matrix_sha256": hashlib.sha256(args.matrix.read_bytes()).hexdigest(),
        "min_obs": MIN_OBS,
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
