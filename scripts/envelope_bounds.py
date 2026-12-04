"""Measure the envelope: the structures the frozen thresholds were verified on.

    python scripts/envelope_bounds.py PARAMS [PARAMS ...] [--seeds 10] [--exclude NAME ...]

For every cell of the calibration files, `--seeds` simulated worlds
(`stage3_power.exposed_world`) are measured as a real run is at registration
(`capstone.structure.factor_structure` on the search period), and each statistic
is averaged over the cell's worlds. The bounds are the range of those cell
averages, in `capstone.envelope.Envelope`'s fields, so a real run is compared
with what was simulated, not with the runs the cells were modelled on. A cell
whose verification failed is left out with `--exclude`. Synthetic only; logged
to the ledger (`synthetic`, `calibration`, `stage3`) before anything is computed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from capstone.runlog import log_run
from capstone.stage3_power import exposed_world
from capstone.structure import factor_structure


def _load_calibrate_stage3():
    path = Path(__file__).resolve().parent / "calibrate_stage3.py"
    spec = importlib.util.spec_from_file_location("calibrate_stage3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cs3 = _load_calibrate_stage3()


def world_statistics(world: dict, seed: int) -> dict:
    """One simulated world of `world` (a cell), measured as a real run is."""
    fs, factors = exposed_world(
        cs3.cg._spec(world),
        cs3.load_structure(world),
        seed,
        history=cs3.factor_history(world),
    )
    measured = factor_structure(fs.returns.iloc[: fs.n_search], fs.family, factors)
    rs = measured["residual_structure"]
    return {
        "within_family_corr": rs["within_family_corr"],
        "across_family_corr": rs["across_family_corr"],
        "ar1_median": rs["ar1"]["median"],
        "excess_kurtosis_median": rs["excess_kurtosis"]["median"],
        "squared_ar1_median": rs["squared_ar1"]["median"],
        "r2_median": measured["r2_median"],
        "idle_share_median": rs["idle_share"]["median"],
    }


def cell_statistics(world: dict, seeds: int) -> dict:
    """The cell's family shape and its statistics averaged over `seeds` worlds."""
    each = [world_statistics(world, seed) for seed in range(seeds)]
    sizes = world["variants"]
    return {
        "name": world["name"],
        "families": len(sizes),
        "fewest_variants": min(sizes),
        "most_variants": max(sizes),
    } | {k: float(np.mean([e[k] for e in each])) for k in each[0]}


def bounds(cells: list[dict]) -> dict:
    """`Envelope` fields spanning `cells` (`cell_statistics` rows)."""

    def span(key):
        return [min(c[key] for c in cells), max(c[key] for c in cells)]

    return {
        "families": span("families"),
        "variants_per_family": [
            min(c["fewest_variants"] for c in cells),
            max(c["most_variants"] for c in cells),
        ],
        "within_family_corr": span("within_family_corr"),
        "max_across_family_corr": span("across_family_corr")[1],
        "max_ar1_median": span("ar1_median")[1],
        "max_excess_kurtosis_median": span("excess_kurtosis_median")[1],
        "max_squared_ar1_median": span("squared_ar1_median")[1],
        "r2_median": span("r2_median"),
        "max_idle_share_median": span("idle_share_median")[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("params", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--out", type=Path, help="also write the cells and bounds as JSON")
    args = parser.parse_args()
    worlds = [
        w
        for path in args.params
        for w in cs3.cells(json.loads(path.read_text(encoding="utf-8")))
        if w["name"] not in args.exclude
    ]
    log_run(
        "generator-envelope",
        params={
            "params": [p.name for p in args.params],
            "cells": [w["name"] for w in worlds],
            "seeds": [0, args.seeds],
            "data_version": "synthetic",
        },
        tags=["synthetic", "calibration", "stage3"],
        notes="the envelope: simulated cells measured as a real run is at registration",
    )
    cells = [cell_statistics(w, args.seeds) for w in worlds]
    result = {"cells": cells, "bounds": bounds(cells)}
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
