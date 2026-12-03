"""Calibrate the gate's thresholds, stage 3 included, over an envelope of structures.

    python scripts/calibrate_stage3.py scripts/calibrate_stage3_<name>.json [--workers 4]
        [--cell NAME ...] [--out rows.csv]
    python scripts/calibrate_stage3.py scripts/calibrate_stage3_<name>.json --summarise rows.csv ...

`calibrate_generator.py` with factor exposure (`capstone.stage3_power`): each
seed's world carries a run's measured loadings on a simulated FF5 + Momentum
path, and a planted family earns alpha (its Sharpe is the information ratio on
the residual). A false discovery is an accepted family with **zero alpha**,
whatever its mean return, so a family that passes on factor premia alone counts
against the rule.

Rules, all on the same worlds:

- `funnel q1 q4 alpha3`: stage 1 bootstrap BH at q1, stage 3 BH at alpha3
  ("none" passes it through, as the funnel does), stage 4 holdout BH at q4;
- `baseline q`: BH at q on the stage-1 bootstrap p-values, the registered
  baseline;
- `baseline+stage3 q alpha3`: the baseline's discoveries that also pass stage 3.

The parameter file is `calibrate_generator.py`'s, with the residual structure
in `within_corr`, `across_corr`, `ar1`, `t_df` and `garch` (the factor share
is added on top), plus `factor_structure` (the path of
`measure_factor_structure.py`'s JSON), `sweep.alpha3`, optionally
`loading_scale` and `factor_draw` ("normal", the default, or "block": a block
bootstrap of the real daily factors over the structure's `factor_dates`), and
optionally `cells`: a list of named overrides of any of these, `seeds` included. Each cell is a
world of the envelope; a rule's worst FDR is its worst over every cell and
setting, its power the mean over cells. `--cell` runs only the cells named, so
an envelope can run a cell at a time, each to its own `--out`; `--summarise`
then reads those rows back and computes nothing. Nothing here reads candidate
returns. Each run is logged to the ledger (`synthetic`, `calibration`,
`stage3`) before anything is computed.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from capstone import funnel, gate
from capstone.calibration import run_baseline
from capstone.data import load_ff5_momentum
from capstone.funnel import Thresholds
from capstone.power import planted_side
from capstone.runlog import log_run
from capstone.stage3_power import (
    FactorStructure,
    accepted_with_stage3,
    exposed_side,
    family_stage3_pvalues,
    planted_returns,
    stage3_bh,
)

REPO = Path(__file__).resolve().parents[1]


def _load_calibrate_generator():
    path = Path(__file__).resolve().parent / "calibrate_generator.py"
    spec = importlib.util.spec_from_file_location("calibrate_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cg = _load_calibrate_generator()


def _structure_json(p: dict) -> dict:
    path = Path(p["factor_structure"])
    path = path if path.is_absolute() else REPO / path
    return json.loads(path.read_text(encoding="utf-8"))


def load_structure(p: dict) -> FactorStructure:
    structure = FactorStructure.from_dict(_structure_json(p))
    return structure.with_loadings_scaled(p.get("loading_scale", 1.0))


@functools.cache
def _factor_history(start: str, end: str) -> pd.DataFrame:
    return load_ff5_momentum().loc[start:end]


def factor_history(p: dict) -> pd.DataFrame | None:
    draw = p.get("factor_draw", "normal")
    if draw not in ("normal", "block"):
        raise ValueError(f"factor_draw must be 'normal' or 'block', got {draw!r}")
    if draw == "normal":
        return None
    return _factor_history(*_structure_json(p)["factor_dates"])


def cells(p: dict) -> list[dict]:
    """The envelope's worlds: `p` with each cell's overrides (or `p` alone)."""
    base = {k: v for k, v in p.items() if k != "cells"}
    if "cells" not in p:
        return [base | {"name": p.get("name", "default")}]
    names = [c["name"] for c in p["cells"]]
    if len(set(names)) != len(names):
        raise ValueError(f"cell names must be unique: {names}")
    return [base | c for c in p["cells"]]


def _alpha3_name(a3) -> str:
    return "none" if a3 is None else str(a3)


def rules(p: dict, stats: pd.DataFrame, p3: pd.Series, min_holdout_obs) -> dict:
    """Every rule's accepted families on one world (`p3`: stage-3 p before BH)."""
    accepted = {}
    for q1 in p["sweep"]["q1"]:
        tested = funnel.screen(stats, Thresholds(stage1="bootstrap", q1=q1))["stage2"]
        s3 = stage3_bh(p3, tested)
        for q4, a3 in itertools.product(p["sweep"]["q4"], [None, *p["sweep"]["alpha3"]]):
            th = Thresholds(stage1="bootstrap", q1=q1, q4=q4)
            accepted[f"funnel q1={q1} q4={q4} alpha3={_alpha3_name(a3)}"] = accepted_with_stage3(
                stats, th, s3, a3, min_holdout_obs=min_holdout_obs
            )
    for q in p["baseline_q"]:
        base = run_baseline(stats, q=q, stage1="bootstrap")
        accepted[f"baseline q={q}"] = base
        s3 = stage3_bh(p3, base)
        for a3 in p["sweep"]["alpha3"]:
            accepted[f"baseline+stage3 q={q} alpha3={a3}"] = base & (s3 <= a3).fillna(False)
    return accepted


def one_seed(args: tuple[dict, int]) -> list[dict]:
    """Every setting and rule on one cell's world for one seed."""
    p, seed = args
    side, factors = exposed_side(cg._spec(p), load_structure(p), seed, history=factor_history(p))
    families = side.stats.index
    family = side.fs.family
    search_end = side.kwargs["search_end"]
    null_p3 = family_stage3_pvalues(
        side.fs.returns, family, side.stats["best"], factors, search_end
    )
    rng = np.random.default_rng(seed)
    min_holdout_obs = cg._min_holdout_obs(p)
    out = []
    for n_real, sharpe in itertools.product(p["n_real"], p["sharpe_real"]):
        if n_real == 0 and sharpe != p["sharpe_real"][0]:
            continue
        targets = list(rng.choice(families, size=n_real, replace=False)) if n_real else []
        stats = planted_side(side, targets, sharpe) if targets else side.stats
        p3 = null_p3.copy()
        if targets:
            returns = planted_returns(side, targets, sharpe)
            p3.loc[targets] = family_stage3_pvalues(
                returns, family, stats["best"].loc[targets], factors, search_end
            )
        real = families.isin(targets)
        for name, by_family in rules(p, stats, p3, min_holdout_obs).items():
            verdict = by_family.reindex(families, fill_value=False).to_numpy()
            out.append(
                {
                    "world": p["name"],
                    "seed": seed,
                    "n_real": n_real,
                    "sharpe": sharpe if n_real else 0.0,
                    "rule": name,
                    "discoveries": int(verdict.sum()),
                    "false": int((verdict & ~real).sum()),
                    "true": int((verdict & real).sum()),
                }
            )
    return out


def summarise_envelope(rows: pd.DataFrame, target: float, margin: float):
    """Per rule over every world: worst FDR, mean power, and the worst world;
    and `calibrate_generator.summarise`'s per-world table."""
    per_world = {
        world: cg.summarise(group.drop(columns="world"), target, margin)[0]
        for world, group in rows.groupby("world")
    }
    table = pd.concat(per_world, names=["world"])
    by = table.groupby("rule")
    by_rule = pd.DataFrame(
        {
            "worst_fdr": by["worst_fdr"].max(),
            "worst_world": by["worst_fdr"].idxmax().map(lambda key: key[0]),
            "mean_power": by["mean_power"].mean(),
            "min_power": by["mean_power"].min(),
            "null_any_false": by["null_any_false"].max(),
        }
    )
    by_rule["safe"] = by_rule["worst_fdr"] <= target - margin
    return by_rule.sort_values(["safe", "mean_power"], ascending=False), table


def jobs_for(worlds: list[dict]) -> list[tuple[dict, int]]:
    """(world, seed) for every seed of each world's `seeds`, its own or the file's."""
    return [(world, seed) for world in worlds for seed in range(*world["seeds"])]


def select_cells(p: dict, names: list[str] | None) -> list[dict]:
    worlds = cells(p)
    if not names:
        return worlds
    unknown = set(names) - {w["name"] for w in worlds}
    if unknown:
        raise ValueError(f"no cell named {sorted(unknown)}")
    return [w for w in worlds if w["name"] in names]


def report(rows: pd.DataFrame, p: dict) -> None:
    by_rule, _ = summarise_envelope(rows, p["target_fdr"], p["margin"])
    pd.set_option("display.width", 200)
    seeds = rows.groupby("world")["seed"].nunique()
    print(f"worlds: {seeds.to_dict()} (seeds each)")
    print(f"\n{by_rule.head(25).round(3).to_string()}")
    baselines = by_rule[by_rule.index.str.startswith("baseline")]
    print(f"\n{baselines.round(3).to_string()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("params", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cell", action="append", help="run only this cell (repeatable)")
    parser.add_argument("--out", type=Path, help="write per-run rows here (CSV)")
    parser.add_argument("--summarise", type=Path, nargs="+", help="summarise saved rows only")
    args = parser.parse_args()
    p = json.loads(args.params.read_text(encoding="utf-8"))
    if args.summarise:
        report(pd.concat([pd.read_csv(f) for f in args.summarise], ignore_index=True), p)
        return
    worlds = select_cells(p, args.cell)
    histories = {}
    for world in worlds:
        load_structure(world)
        history = factor_history(world)
        if history is not None:
            histories[world["name"]] = gate.factors_frame_digest(history)
        cg._min_holdout_obs(world)
    log_run(
        "generator-calibration",
        params={k: v for k, v in p.items() if k != "seeds"}
        | {
            "seeds": list(p["seeds"]),
            "cells_run": [w["name"] for w in worlds],
            "data_version": "synthetic",
            "factor_history_digests": histories,
        },
        tags=["synthetic", "calibration", "stage3"],
        notes=f"{args.params.name}; capstone.stage3_power worlds, stage 1 bootstrap",
    )
    jobs = jobs_for(worlds)
    print(f"{len(worlds)} worlds, {len(jobs)} world-seeds; target FDR {p['target_fdr']}")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = pd.DataFrame([r for batch in pool.map(one_seed, jobs) for r in batch])
    if args.out:
        rows.to_csv(args.out, index=False)
    report(rows, p)


if __name__ == "__main__":
    main()
