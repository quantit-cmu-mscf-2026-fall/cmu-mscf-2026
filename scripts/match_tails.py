"""Pick the t and GARCH settings whose simulated residuals match a run's measured tails.

    python scripts/match_tails.py scripts/match_tails_stage3.json [--workers 4]

The stage-3 calibration simulates residuals with Student-t innovations and a
GARCH(1,1) variance (`synth.make_return_matrix`'s `t_df` and `garch`). This
simulates every (t_df, garch) pair of the file's grid, measures the result with
`measure_generator.measure`, the measurement the run's residuals went through,
and ranks the pairs by their distance to each target: the run's median excess
kurtosis and median autocorrelation of squared returns, read from its
`measure_factor_structure.py` JSON. Synthetic only; logged to the ledger
(`synthetic`, `calibration`, `stage3`) before anything is computed.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from capstone import power
from capstone.runlog import log_run

REPO = Path(__file__).resolve().parents[1]


def _load_measure_generator():
    path = Path(__file__).resolve().parent / "measure_generator.py"
    spec = importlib.util.spec_from_file_location("measure_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def targets(p: dict) -> dict[str, tuple[float, float]]:
    """Per run, its residuals' (median excess kurtosis, median squared-return AR(1))."""
    out = {}
    for name, path in p["targets"].items():
        rs = json.loads((REPO / path).read_text(encoding="utf-8"))["residual_structure"]
        out[name] = (rs["excess_kurtosis"]["median"], rs["squared_ar1"]["median"])
    return out


def distance(kurt: float, sq_ar1: float, target: tuple[float, float]) -> float:
    """Kurtosis compared on a log scale, squared-return AR(1) relative to its target."""
    return float(np.hypot(np.log(kurt / target[0]), (sq_ar1 - target[1]) / target[1]))


def simulate(args: tuple[dict, float | None, tuple[float, float]]) -> dict:
    """One grid point's measured tails, averaged over the file's seeds."""
    p, t_df, garch = args
    measure = _load_measure_generator().measure
    measured = []
    for seed in range(*p["seeds"]):
        spec = power.PowerSpec.from_years(
            search_years=p["search_years"],
            holdout_years=p["holdout_years"],
            variants=p["variants"],
            within_corr=p["within_corr"],
            across_corr=p["across_corr"],
            ar1=p["ar1"],
            t_df=t_df,
            garch=garch,
            n_boot=0,
        )
        fs = power.null_world(spec, seed)
        m = measure(fs.returns.iloc[: fs.n_search], fs.family)
        measured.append((m["excess_kurtosis"]["median"], m["squared_ar1"]["median"]))
    kurt, sq_ar1 = np.mean(measured, axis=0)
    return {"t_df": t_df, "garch": list(garch), "kurt": kurt, "sq_ar1": sq_ar1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("params", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    p = json.loads(args.params.read_text(encoding="utf-8"))
    goal = targets(p)
    grid = [(p, t, tuple(g)) for t, g in itertools.product(p["t_df"], p["garch"])]
    log_run(
        "generator-tail-match",
        params=p | {"data_version": "synthetic", "target_values": goal},
        tags=["synthetic", "calibration", "stage3"],
        notes="t and GARCH residual tails matched to measured kurtosis and squared-return AR(1)",
    )
    with ProcessPoolExecutor(args.workers) as pool:
        result = pd.DataFrame(list(pool.map(simulate, grid)))
    pd.set_option("display.width", 160)
    for name, target in goal.items():
        result[name] = [
            distance(k, s, target) for k, s in zip(result.kurt, result.sq_ar1, strict=True)
        ]
        print(f"\n{name}: target kurtosis {target[0]}, squared-return AR(1) {target[1]}")
        print(result.sort_values(name).head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
