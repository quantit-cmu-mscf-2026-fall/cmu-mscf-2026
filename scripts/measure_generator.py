"""Measure a generator's search structure from its performance matrix.

    python scripts/measure_generator.py --matrix <run>_matrix.parquet \
        --summary <run>_summary.parquet [--out structure.json]

The calibration (`docs/validation/framework.md`, "Calibration") simulates
candidate sets whose structure matches the real generator's output. This
measures that structure: how many variants each hypothesis family searched,
how correlated variants are within and across families, and how their returns
behave over time (autocorrelation, tails, volatility clustering).

It reads only the return matrix and each variant's family. It never keeps or
reports a mean, Sharpe ratio or p-value (returns are only centred), so nothing
it reports says whether any strategy works, and the thresholds calibrated from
it can't be steered by which real candidates look good. A matrix with any date on
or after `gate.HOLDOUT_OPENS` is refused before anything is measured or logged.
The result is logged to the ledger (tags `synthetic` and `methodology`:
bookkeeping, not a trial) before it is printed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from capstone.runlog import log_run
from capstone.structure import MIN_OVERLAP, measure, search_period_only

__all__ = ["MIN_OVERLAP", "main", "measure", "search_period_only"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="the run's manifest, for its ids")
    parser.add_argument("--out", type=Path, help="also write the structure as JSON here")
    args = parser.parse_args()

    returns = pd.read_parquet(args.matrix)
    if "date" in returns.columns:
        returns = returns.set_index("date")
    returns = search_period_only(returns.set_axis(pd.DatetimeIndex(returns.index)))
    # Only the family label: the summary's performance columns are never loaded.
    family = pd.read_parquet(args.summary, columns=["hypothesis_id"])["hypothesis_id"]

    params = {"matrix": args.matrix.name, "min_overlap": MIN_OVERLAP}
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        params |= {k: manifest.get(k) for k in ("run_id", "data_version", "matrix_digest")}

    structure = measure(returns, family)
    log_run(
        "generator-structure",
        params=params,
        metrics=structure,
        tags=["synthetic", "methodology", "calibration"],
        notes="structure only: no mean, Sharpe or p-value is read",
    )
    if args.out:
        args.out.write_text(json.dumps(structure, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(structure, indent=2))


if __name__ == "__main__":
    main()
