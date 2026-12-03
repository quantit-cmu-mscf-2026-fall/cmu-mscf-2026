"""Stage 3 in simulated worlds: factor exposure, planted alpha, the gate's spanning test.

A world here is a `capstone.power` null world that also carries factor
exposure measured from a real run (`scripts/measure_factor_structure.py`),
on one simulated FF5 + Momentum path per seed (`simulate_factors`):

- **Exposure**: each family takes the mean loadings of a measured family drawn
  at random, and each variant those plus normal noise at the measured
  within-family spread. Loadings are rescaled by
  `power.VOL / median_daily_resid_vol`, so a variant at the run's median
  residual volatility has the measured factor share of variance.
- **Alpha**: `power.plant` on top, so a planted Sharpe is the information ratio
  on the residual (alpha over residual volatility), and a null family has zero
  alpha whatever its mean return.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from capstone import funnel, gate
from capstone.calibration import FamilySet
from capstone.data import FF5_MOMENTUM_COLUMNS, FF5_MOMENTUM_REGRESSORS
from capstone.evaluate import bh_adjusted
from capstone.funnel import Thresholds
from capstone.power import PERIODS_PER_YEAR, VOL, NullSide, PowerSpec, null_world, plant

__all__ = [
    "FactorStructure",
    "accepted_with_stage3",
    "exposed_side",
    "exposed_world",
    "family_stage3_pvalues",
    "planted_returns",
    "simulate_factors",
    "stage3_bh",
    "stage3_pvalues",
]

_EXPOSURE_SEED_STREAM = 31
MEAN_BLOCK_DAYS = PERIODS_PER_YEAR // 4


@dataclass(frozen=True)
class FactorStructure:
    """A run's measured factor structure (`measure_factor_structure.py` output)."""

    family_loadings: np.ndarray
    within_std: np.ndarray
    daily_factor_mean: np.ndarray
    daily_factor_cov: np.ndarray
    median_daily_resid_vol: float

    def __post_init__(self) -> None:
        k = len(FF5_MOMENTUM_REGRESSORS)
        if self.family_loadings.ndim != 2 or self.family_loadings.shape[1] != k:
            raise ValueError(f"family_loadings must be families x {k}")
        if len(self.family_loadings) == 0:
            raise ValueError("family_loadings needs at least one measured family")
        if self.within_std.shape != (k,) or self.daily_factor_mean.shape != (k,):
            raise ValueError(f"within_std and daily_factor_mean need {k} entries")
        if self.daily_factor_cov.shape != (k, k):
            raise ValueError(f"daily_factor_cov must be {k} x {k}")
        if (self.within_std < 0).any():
            raise ValueError("within_std cannot be negative")
        if np.linalg.eigvalsh(self.daily_factor_cov).min() < -1e-12:
            raise ValueError("daily_factor_cov must be positive semi-definite")
        if not self.median_daily_resid_vol > 0:
            raise ValueError("median_daily_resid_vol must be positive")

    @classmethod
    def from_dict(cls, d: dict) -> FactorStructure:
        names = FF5_MOMENTUM_REGRESSORS
        return cls(
            family_loadings=np.array(
                [[row[n] for n in names] for row in d["family_loadings"].values()], dtype=float
            ),
            within_std=np.array([d["within_family_loading_std"][n] for n in names], dtype=float),
            daily_factor_mean=np.array([d["factor_mean"][n] for n in names], dtype=float),
            daily_factor_cov=np.array(d["factor_cov"], dtype=float),
            median_daily_resid_vol=float(d["resid_vol_median"]),
        )

    def with_loadings_scaled(self, scale: float) -> FactorStructure:
        """The same structure with every loading, and their spread, times `scale`."""
        if not scale > 0:
            raise ValueError(f"scale must be positive, got {scale}")
        return replace(
            self, family_loadings=self.family_loadings * scale, within_std=self.within_std * scale
        )


def simulate_factors(
    structure: FactorStructure,
    dates: pd.DatetimeIndex,
    seed: int,
    history: pd.DataFrame | None = None,
):
    """One seed's daily FF5 + Mom path on `dates` (`RF` = 0): normal draws, or
    a stationary block bootstrap of `history`'s rows (mean block `MEAN_BLOCK_DAYS`)."""
    rng = np.random.default_rng([seed, _EXPOSURE_SEED_STREAM, 0])
    if history is None:
        draws = rng.multivariate_normal(
            structure.daily_factor_mean, structure.daily_factor_cov, len(dates)
        )
    else:
        draws = history[FF5_MOMENTUM_REGRESSORS].dropna().to_numpy(dtype=float)
        draws = draws[_stationary_bootstrap_rows(len(draws), len(dates), rng)]
    frame = pd.DataFrame(draws, index=dates, columns=FF5_MOMENTUM_REGRESSORS)
    frame["RF"] = 0.0
    return frame[FF5_MOMENTUM_COLUMNS]


def _stationary_bootstrap_rows(n_history: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Row numbers of a stationary bootstrap: blocks of geometric length, wrapping."""
    if n_history < MEAN_BLOCK_DAYS:
        raise ValueError(f"the factor history needs at least {MEAN_BLOCK_DAYS} rows")
    new_block = rng.random(n) < 1.0 / MEAN_BLOCK_DAYS
    new_block[0] = True
    block = np.cumsum(new_block) - 1
    first = np.flatnonzero(new_block)
    starts = rng.integers(n_history, size=len(first))
    return (starts[block] + np.arange(n) - first[block]) % n_history


def _loadings(structure: FactorStructure, family: pd.Series, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, _EXPOSURE_SEED_STREAM, 1])
    families = pd.Index(family.unique())
    pick = rng.integers(len(structure.family_loadings), size=len(families))
    base = structure.family_loadings[pick][families.get_indexer(family)]
    noise = rng.normal(0.0, 1.0, base.shape) * structure.within_std
    return (base + noise) * (VOL / structure.median_daily_resid_vol)


def exposed_world(
    spec: PowerSpec,
    structure: FactorStructure,
    seed: int,
    *,
    history: pd.DataFrame | None = None,
) -> tuple[FamilySet, pd.DataFrame]:
    """`power.null_world` with factor exposure added, and its factor frame
    (`simulate_factors`, from `history` when given). No statistics."""
    fs = null_world(spec, seed)
    factors = simulate_factors(structure, fs.returns.index, seed, history)
    exposure = factors[FF5_MOMENTUM_REGRESSORS].to_numpy() @ _loadings(structure, fs.family, seed).T
    returns = fs.returns + pd.DataFrame(
        exposure, index=fs.returns.index, columns=fs.returns.columns
    )
    return FamilySet(returns, fs.family, fs.truth, fs.n_search, fs.n_holdout), factors


def exposed_side(
    spec: PowerSpec,
    structure: FactorStructure,
    seed: int,
    *,
    history: pd.DataFrame | None = None,
) -> tuple[NullSide, pd.DataFrame]:
    """`power.null_side` on `exposed_world`, and its factor frame."""
    world, factors = exposed_world(spec, structure, seed, history=history)
    dates = world.returns.index
    ends = dict(search_end=dates[world.n_search - 1], holdout_start=dates[world.n_search])
    kwargs = dict(**ends, n_boot=spec.n_boot, seed=seed, q=spec.bootstrap_q)
    stats = funnel.family_statistics(world.returns, world.family, **kwargs)["reuse"]
    return NullSide(world, kwargs, stats), factors


def planted_returns(side: NullSide, targets: Sequence, sharpe: float) -> pd.DataFrame:
    """The world's returns with `targets` planted at `sharpe`, as `planted_side` plants them."""
    returns = side.fs.returns
    for target in targets:
        returns = plant(returns, side.fs.family, target, sharpe)
    return returns


def family_stage3_pvalues(
    returns: pd.DataFrame,
    family: pd.Series,
    best: pd.Series,
    factors: pd.DataFrame,
    search_end,
) -> pd.Series:
    """Per family in `best` (family -> chosen variant), the gate's stage-3 p
    before BH: the chosen variant's spanning p adjusted for its k variants.
    Search period only."""
    p, _ = gate._stage3_family_pvalues(
        returns.loc[:search_end], family, best, factors.loc[:search_end]
    )
    return p


def stage3_bh(pvalues: pd.Series, tested: pd.Series) -> pd.Series:
    """The gate's stage-3 statistic: BH across the `tested` families' p (NaN
    where untested)."""
    names = tested.index[tested.to_numpy(dtype=bool)]
    out = pd.Series(np.nan, index=tested.index, dtype=float)
    out.loc[names] = bh_adjusted(pvalues.loc[names])
    return out


def stage3_pvalues(
    returns: pd.DataFrame,
    family: pd.Series,
    stats: pd.DataFrame,
    tested: pd.Series,
    factors: pd.DataFrame,
    search_end,
) -> pd.Series:
    """The gate's stage-3 statistic per family (`stage3_bh` of
    `family_stage3_pvalues` on the `tested` families)."""
    best = stats["best"][tested.reindex(stats.index, fill_value=False).astype(bool)]
    return stage3_bh(family_stage3_pvalues(returns, family, best, factors, search_end), tested)


def accepted_with_stage3(
    stats: pd.DataFrame,
    th: Thresholds,
    s3_stat: pd.Series | None,
    alpha3: float | None,
    *,
    min_holdout_obs: int | None = None,
) -> pd.Series:
    """`funnel.run_funnel`'s stage-4 verdict with stage 3 measured at `alpha3`
    (None: passed through, as the funnel does)."""
    stages = funnel.screen(stats, th)
    stage3 = stages["stage2"]
    if alpha3 is not None:
        stage3 = stage3 & (s3_stat.reindex(stage3.index) <= alpha3).fillna(False)
    covered = None if min_holdout_obs is None else stats["ho_n_obs"] >= min_holdout_obs
    return stage3 & funnel._final_gate(stats, stage3, th, covered=covered)
