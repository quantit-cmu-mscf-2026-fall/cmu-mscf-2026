"""A generator's search structure, measured from its performance matrix.

- `measure`: how many variants each family searched, their correlation within
  and across families, and how their returns behave over time
  (autocorrelation, tails, volatility clustering, idle days);
- `factor_fits`: each variant's loadings on daily FF5 + Momentum, its R^2 and
  residual volatility, and the residual matrix;
- `factor_structure`: the families' mean loadings and their spread, the R^2's
  median and quartiles, the median residual volatility, `measure` on the
  residuals, and the factors' own mean and covariance. It raises ValueError
  when no variant has `MIN_FIT_OBS` dates with a return and a factor row.

Neither keeps or reports a variant's mean, intercept, Sharpe ratio or
p-value (returns are only centred, and an intercept is fitted but dropped),
so nothing measured says whether a strategy works. `search_period_only`
refuses a matrix that reaches the holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capstone.data import FF5_MOMENTUM_REGRESSORS
from capstone.gate import HOLDOUT_OPENS

__all__ = [
    "MIN_FIT_OBS",
    "MIN_OVERLAP",
    "factor_fits",
    "factor_structure",
    "measure",
    "search_period_only",
]

MIN_OVERLAP = 252  # days two variants must share for their correlation to count
MIN_FIT_OBS = 252


def search_period_only(returns: pd.DataFrame) -> pd.DataFrame:
    """`returns` unchanged; raises ValueError if any date is on or after `HOLDOUT_OPENS`."""
    last = returns.index.max()
    if len(returns) and last.date() >= HOLDOUT_OPENS:
        raise ValueError(
            f"the matrix runs to {last.date()}, past the search period: the holdout opens "
            f"{HOLDOUT_OPENS}, and its structure is not measured"
        )
    return returns


def _pair_means(corr: pd.DataFrame, family: pd.Series) -> tuple[float, float, float]:
    """Mean pairwise correlation within a family, across families, and within a factor."""
    c = corr.to_numpy()
    fam = family.reindex(corr.index).to_numpy()
    factor = np.array([v.split("-")[0] for v in corr.index])
    upper = np.triu(np.ones_like(c, dtype=bool), k=1) & np.isfinite(c)
    same_fam = fam[:, None] == fam[None, :]
    same_factor = factor[:, None] == factor[None, :]
    return (
        float(c[upper & same_fam].mean()),
        float(c[upper & ~same_fam].mean()),
        float(c[upper & same_factor].mean()),
    )


def _within_by_family(corr: pd.DataFrame, family: pd.Series) -> dict[str, float]:
    """Mean pairwise correlation within each family, so no one family's pairs dominate."""
    out = {}
    for name, members in family.groupby(family).groups.items():
        c = corr.loc[members, members].to_numpy()
        upper = np.triu(np.ones_like(c, dtype=bool), k=1) & np.isfinite(c)
        out[str(name)] = round(float(c[upper].mean()), 4)
    return out


def _live(s: pd.Series) -> pd.Series:
    """`s` from its first to its last return: days before inception are not idle days."""
    return s.loc[s.first_valid_index() : s.last_valid_index()]


def _mean_run(idle: pd.Series) -> float:
    """Mean length of a variant's runs of idle (NaN) days; NaN if never idle."""
    flags = np.r_[False, idle.to_numpy(), False].astype(int)
    starts, ends = np.flatnonzero(np.diff(flags) == 1), np.flatnonzero(np.diff(flags) == -1)
    return float((ends - starts).mean()) if len(starts) else np.nan


def measure(returns: pd.DataFrame, family: pd.Series) -> dict:
    """Structure of a dates x variants matrix with one family label per variant."""
    returns = returns[family.index]
    corr = returns.corr(min_periods=MIN_OVERLAP)
    within, across, within_factor = _pair_means(corr, family)
    by_family = _within_by_family(corr, family)

    demeaned = returns - returns.mean()  # centred only; the mean itself is never kept
    ar1 = returns.apply(lambda s: s.dropna().autocorr(1))
    sq_ar1 = (demeaned**2).apply(lambda s: s.dropna().autocorr(1))
    kurt = returns.apply(lambda s: s.dropna().kurt())  # excess kurtosis
    days = returns.notna().sum()
    live = {c: _live(returns[c]) for c in returns.columns if returns[c].notna().any()}
    idle_share = pd.Series({c: s.isna().mean() for c, s in live.items()})
    idle_runs = pd.Series({c: _mean_run(s.isna()) for c, s in live.items()})
    variants = family.value_counts()

    def q(s: pd.Series) -> dict:
        p25, p50, p75 = s.quantile([0.25, 0.5, 0.75])
        return {"p25": round(p25, 4), "median": round(p50, 4), "p75": round(p75, 4)}

    return {
        "n_families": int(variants.size),
        "variants_per_family": sorted(int(v) for v in variants),
        "n_variants": int(variants.sum()),
        "n_dates": int(len(returns)),
        "dates": [str(returns.index.min().date()), str(returns.index.max().date())],
        "days_per_variant": q(days),
        "idle_share": q(idle_share),
        "idle_run": q(idle_runs.dropna()),
        "within_family_corr": round(within, 4),
        "across_family_corr": round(across, 4),
        "within_factor_corr": round(within_factor, 4),
        "within_family_corr_by_family": by_family,
        "within_family_corr_family_median": round(float(np.median(list(by_family.values()))), 4),
        "ar1": q(ar1),
        "excess_kurtosis": q(kurt),
        "squared_ar1": q(sq_ar1),
    }


def factor_fits(returns: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per variant, loadings and R^2 (rows: variants), and the residual matrix.

    Each column is fitted on its own dates with returns and a complete factor
    row; a column with fewer than `MIN_FIT_OBS` such dates, or constant on them (a
    variant that never trades), is left out of both.
    """
    x_all = factors[FF5_MOMENTUM_REGRESSORS].reindex(returns.index)
    complete = x_all.notna().all(axis=1)
    fits, residuals = {}, {}
    for name in returns.columns:
        y = returns[name].where(complete).dropna()
        if len(y) < MIN_FIT_OBS or y.nunique() < 2:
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
    if fits.empty:
        raise ValueError(
            f"no variant has {MIN_FIT_OBS} dates with a return and a complete factor row"
        )
    fam = family.reindex(fits.index)
    loadings = fits[FF5_MOMENTUM_REGRESSORS]
    family_loadings = loadings.groupby(fam).mean()
    within_std = (loadings - family_loadings.loc[fam].set_axis(loadings.index)).std()
    dates = residuals.dropna(how="all").index
    x = factors[FF5_MOMENTUM_REGRESSORS].reindex(dates).dropna()
    residual_structure = measure(residuals, fam)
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
