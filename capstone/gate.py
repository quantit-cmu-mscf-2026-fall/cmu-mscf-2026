"""The acceptance gate's registration: fix the configuration before scoring.

`docs/validation/framework.md` gives the funnel its stages (`capstone.funnel`)
and the scorecard its shape (`capstone.scorecard`). For the gate's decision
to be trusted, everything it decides with is fixed before any stage runs:

- **`GateConfig`** holds the thresholds, the bootstrap draws and seed, the
  search and holdout dates, the generator, the data version, the ledger
  scope of the trial count, and the digest of stage 3's factor frame (None
  for no stage-3 test). Its hash is SHA-256 of its canonical
  JSON content, so equal content hashes equally in every process.
- **`register`** logs the config and its hash to the ledger
  (`runlog.log_run`, tags "gate" and "synthetic") before anything is scored.
  Registering the same content twice logs once and returns the first entry,
  so a repeat leaves no second record. A changed config has a different
  hash, so it has no registration until it is registered itself.
- **Input checks** that the run will make before it opens anything:
  returns indexed by increasing dates, a family label for every column, no
  date after `search_end`, and enough bootstrap draws for the stage-1
  bootstrap to resolve BH at `q1` across the families (`required_n_boot`).

The gate's own ledger entries carry the tag "gate" and are never counted as
trials (`_trial_count`). They also carry "synthetic", the runlog convention
for methodology entries, so `runlog.trial_count(exclude_tags=["synthetic"])`
leaves them out too; `python -m capstone.runlog stats` still lists them under
their own name.

`run_gate` is the run itself:

1. **Registered, once.** It refuses a config whose hash has no registration
   entry (`GateNotRegistered`; a config changed after registration has a
   different hash, so it is refused too) and a hash whose holdout was already
   looked at (`HoldoutAlreadyOpened`). The look is a `gate-holdout-look`
   ledger entry written before the holdout provider is called, and it is
   written even when no family reaches stage 4: otherwise a screen that
   passed nothing could be repeated on another candidate set under the same
   registration until something did. Looks are read from the raw ledger, so a
   ledger correction cannot undo one.
2. **Authorised.** The caller names who authorises the look (`authorizer`, a
   non-blank string). It is checked before anything is read and recorded in
   the look entry. There is no default and no inferred authorizer: who may
   authorise the real holdout is a team decision (DECISIONS D-5).
3. **Blind.** Stages 1-3 get the search period only (a date after
   `search_end` is refused). The holdout comes from the caller's `holdout`
   provider, asked once, after the look is logged, for the stage-3 survivors'
   chosen variants and the registered holdout dates. Checks that can fail
   (inputs, bootstrap size, trial count, stages 1-3, graded scores) run
   before the look, so a failure there does not spend it.
   The provider's answer is refused unless it is exactly those columns on
   dates in [`holdout_start`, `holdout_end`], finite (the look stays spent).
   A survivor with no holdout returns fails stage 4.
4. **Graded scores never decide.** `grading` computes them from the search
   period; nothing reads them back.
5. **The decision rule decides `accepted`.** The config carries a `DecisionRule`
   (a hashed field; `load_registered` reads the registered one): the baseline
   is BH at its q on the stage-1 bootstrap p-values, the funnel is every stage
   passing. The funnel's verdict stays on the card as `funnel_pass` either way.
6. **Stage 3 is measured only when the config registers it.** A config with
   `factors_digest` and `thresholds.alpha3` set tests each stage-2 survivor's
   chosen variant (search period) with `spanning.factor_alpha` against the
   frame passed as `factors`, whose digest (`factors_frame_digest`) must be
   the registered one. The returns are tested as excess returns, as given:
   the gate's matrix is dollar-neutral long-short (the backtest default), so
   no `RF` is subtracted. The one-sided alpha p-values are BH-adjusted across
   the families tested and must be <= `alpha3`. Before that, each p is
   adjusted for the family's k variants (`search_adjusted_pvalue`, rho from
   the variants' residual correlation on the factors). This is not stage 1's
   correction repeated: stage 1 tests mean return, stage 3 the chosen
   variant's alpha, and because variants of one idea share their factor
   exposure, choosing the best Sharpe also chooses a high alpha estimate, so
   the chosen variant's raw alpha p is anti-conservative. A config with neither passes stage 2's
   survivors through (`s3_measured` False), exactly as before; one with only
   one of them is refused.

The gate's own ledger entries carry the tags "gate" and "synthetic" and are
never counted as trials (`_trial_count`).
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import inspect
import json
import math
import numbers
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from capstone import funnel, grading, holdout_authority, runlog, spanning
from capstone.data import FF5_MOMENTUM_REGRESSORS
from capstone.evaluate import average_correlation, bh_adjusted
from capstone.funnel import Thresholds, thresholds_dict
from capstone.scorecard import (
    SCORECARD_COLUMNS,
    DecisionRule,
    GateHeader,
    GateResult,
    TrialScope,
)
from capstone.search_fdr import search_adjusted_pvalue

__all__ = [
    "DEFAULT_MIN_HOLDOUT_COVERAGE",
    "GATE_TAG",
    "HOLDOUT_OPENS",
    "LOOK_NAME",
    "REGISTRATION_NAME",
    "SYNTHETIC_DATA_VERSION",
    "SYNTHETIC_TAG",
    "DecisionRule",
    "GateConfig",
    "GateNotRegistered",
    "HoldoutAlreadyOpened",
    "HoldoutProvider",
    "TrialScope",
    "factors_frame_digest",
    "load_registered",
    "register",
    "required_holdout_obs",
    "required_n_boot",
    "run_gate",
]

REGISTRATION_NAME = "gate-registration"
LOOK_NAME = "gate-holdout-look"
GATE_TAG = "gate"
# runlog's convention for entries that are not trials of a strategy.
SYNTHETIC_TAG = "synthetic"
# The only `data_version` allowed to search past HOLDOUT_OPENS: simulated data.
SYNTHETIC_DATA_VERSION = "synthetic"
# The first day of the real holdout (`docs/validation.md`, "Holdout | 2021-01-01
# to 2025-12-31 | The final stage only"). Real data's search period must end
# before it. One constant: the docs name it, and a test keeps them equal.
HOLDOUT_OPENS = datetime.date(2021, 1, 1)
# Stage 4's minimum holdout coverage per survivor (`GateConfig.min_holdout_coverage`).
DEFAULT_MIN_HOLDOUT_COVERAGE = 0.5
# Annualises stage 3's daily alpha for the scorecard.
TRADING_DAYS = 252


# Stage 4's source of holdout returns: (variant ids, holdout_start, holdout_end),
# plus the look's access under a protocol (`run_gate`), -> dates x those variants,
# on holdout dates only. The gate ships no provider:
# the caller supplies one, and it is called only after the look is logged.
HoldoutProvider = Callable[..., pd.DataFrame]


class GateNotRegistered(RuntimeError):
    """`run_gate` was given a config whose hash is not on the ledger."""


class HoldoutAlreadyOpened(RuntimeError):
    """The holdout has been looked at under this config hash already."""


def _canonical_scope(scope: TrialScope) -> TrialScope:
    """`scope` with its tags sorted and de-duplicated, so equal scopes are equal."""
    if not isinstance(scope, TrialScope):
        raise TypeError(f"trial_scope must be a TrialScope, not {type(scope).__name__}")
    if scope.name is not None and not isinstance(scope.name, str):
        raise TypeError("trial_scope.name must be a string or None")
    tags = {}
    for field_name in ("include_tags", "exclude_tags"):
        value = getattr(scope, field_name)
        if value is not None and not all(isinstance(t, str) for t in value):
            raise TypeError(f"trial_scope.{field_name} must hold strings")
        tags[field_name] = None if value is None else tuple(sorted(set(value)))
    return TrialScope(name=scope.name, **tags)


@dataclass(frozen=True, kw_only=True)
class GateConfig:
    """Everything the gate decides with, fixed before it runs.

    Dates may be given as anything `pd.Timestamp` reads; they are stored as
    ISO dates, so equal dates hash equally. `data_version` is recorded with
    the registration, as every ledger entry records its data (`CLAUDE.md`).
    `generator` names what produced the candidates (agent, model, prompt
    set), so a registration says which generator its thresholds judge.
    `factors_digest` is the SHA-256
    hex digest of stage 3's factor frame, or None for no stage-3 test.

    Unless `data_version` is "synthetic", `search_end` must be before
    `HOLDOUT_OPENS` (2021-01-01): the real holdout is for the final stage only,
    so a config that searches into it is refused when it is built, before it
    can be registered or run.

    `min_holdout_coverage` is the share of the registered holdout's business
    days (`holdout_start` to `holdout_end`) on which a survivor's chosen
    variant must have a return, or it fails stage 4 untested, staying in the
    stage-4 family at p = 1. The default is one half, for three reasons. The
    thresholds were calibrated on a full-length holdout, and a variant seen
    on a fraction of it is a shorter, different test: the Sharpe's standard
    error grows as 1 / sqrt(n), so half the days is already 41% wider, and
    below that the p-value is mostly noise (a survivor seen on 3 of 756
    days reported a Sharpe of 18 and p = 0.02). A strategy can be out of
    the market on many days (NaN is a missing return, never a zero), so
    demanding every day would fail honest, selective strategies. And
    business days overstate a trading calendar by about 3.5% (holidays), so a
    bar at half leaves room for that. It is a guard, not a calibrated value.
    It is in the hashed config, so changing it re-registers the gate. At
    least 2 returns are always needed (`funnel.MIN_PERIOD_OBS`).

    `decision_rule` is which column decides `accepted` (the baseline, BH at
    its q on the bootstrap family p-values, or the funnel). It is in the
    hashed config, so changing the rule or its q re-registers the gate.

    `seed` and `n_boot` are integers (NumPy integers are stored as ints; a
    float or bool is refused, so a fractional value can't hash like its
    truncation). The trial scope's tags are stored sorted and without
    duplicates, so equal scopes hash equally.
    """

    search_end: str
    holdout_start: str
    holdout_end: str
    data_version: str
    generator: str
    thresholds: Thresholds = field(default_factory=lambda: Thresholds(stage1="bootstrap"))
    n_boot: int = 1999
    seed: int = 0
    trial_scope: TrialScope = field(default_factory=TrialScope)
    factors_digest: str | None = None
    min_holdout_coverage: float = DEFAULT_MIN_HOLDOUT_COVERAGE
    decision_rule: DecisionRule = field(default_factory=lambda: DecisionRule("funnel"))

    def __post_init__(self) -> None:
        dates = {}
        for name in ("search_end", "holdout_start", "holdout_end"):
            value = getattr(self, name)
            stamp = None if value is None else pd.Timestamp(value)
            if stamp is None or pd.isna(stamp):
                raise ValueError(f"{name} is required (got {value!r})")
            dates[name] = stamp.date()
            object.__setattr__(self, name, stamp.date().isoformat())
        # Compare the dates themselves: as strings a missing date ("NaT") sorts last.
        if not dates["search_end"] < dates["holdout_start"] <= dates["holdout_end"]:
            raise ValueError("need search_end < holdout_start <= holdout_end")
        if self.data_version != SYNTHETIC_DATA_VERSION and dates["search_end"] >= HOLDOUT_OPENS:
            raise ValueError(
                f"search_end {dates['search_end']} is not before {HOLDOUT_OPENS}, where the real "
                f"holdout begins: stages 1-3 would score it. Only data_version="
                f"{SYNTHETIC_DATA_VERSION!r} may search that late (docs/validation.md)"
            )
        for name in ("n_boot", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Integral):
                raise TypeError(f"{name} must be an integer, not {type(value).__name__}: {value!r}")
            object.__setattr__(self, name, int(value))
        coverage = self.min_holdout_coverage
        if isinstance(coverage, bool | np.bool_) or not isinstance(coverage, numbers.Real):
            raise TypeError(f"min_holdout_coverage must be a real number, not {coverage!r}")
        if not 0.0 < float(coverage) <= 1.0:
            raise ValueError(f"min_holdout_coverage must be in (0, 1], got {coverage!r}")
        object.__setattr__(self, "min_holdout_coverage", float(coverage))
        if self.thresholds.promote != "accept":
            raise ValueError(
                'promote="incubate" is not wired into the gate yet: it would be registered '
                "and then never emitted. Use promotion.decide on a decided card."
            )
        if not isinstance(self.decision_rule, DecisionRule):
            raise TypeError(
                f"decision_rule must be a DecisionRule, not {type(self.decision_rule).__name__}"
            )
        object.__setattr__(self, "trial_scope", _canonical_scope(self.trial_scope))
        if self.n_boot < 0 or (self.thresholds.stage1 == "bootstrap" and self.n_boot == 0):
            raise ValueError("n_boot must be positive for the bootstrap stage-1 gate")
        if not self.data_version:
            raise ValueError("data_version is required")
        if not isinstance(self.generator, str) or not self.generator.strip():
            raise ValueError("generator is required: thresholds belong to a generator")
        digest = self.factors_digest
        if digest is not None and not re.fullmatch("[0-9a-f]{64}", str(digest)):
            raise ValueError("factors_digest must be a SHA-256 hex digest or None")

    def to_dict(self) -> dict:
        """Plain JSON content: what is registered and hashed."""
        scope = self.trial_scope
        return {
            "search_end": self.search_end,
            "holdout_start": self.holdout_start,
            "holdout_end": self.holdout_end,
            "data_version": self.data_version,
            "generator": self.generator,
            "thresholds": thresholds_dict(self.thresholds),
            "n_boot": self.n_boot,
            "seed": self.seed,
            "trial_scope": {
                "name": scope.name,
                "include_tags": None if scope.include_tags is None else list(scope.include_tags),
                "exclude_tags": list(scope.exclude_tags),
            },
            "factors_digest": self.factors_digest,
            "min_holdout_coverage": self.min_holdout_coverage,
            "decision_rule": {
                "rule": self.decision_rule.rule,
                "q": self.decision_rule.q,
                "method": self.decision_rule.method,
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> GateConfig:
        data = dict(data)
        data["thresholds"] = Thresholds(**data["thresholds"])
        data["trial_scope"] = TrialScope(**data["trial_scope"])
        if "decision_rule" in data:
            data["decision_rule"] = DecisionRule.from_dict(data["decision_rule"])
        return cls(**data)

    @property
    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of `to_dict`: stable across processes."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _entries_for(name: str, config_hash: str) -> list[dict]:
    return [
        e
        for e in runlog.read_entries()
        if e.get("name") == name and (e.get("params") or {}).get("config_hash") == config_hash
    ]


def register(config: GateConfig) -> dict:
    """Pre-register `config` on the ledger; returns its registration entry.

    Registering the same content twice logs once and returns the first entry
    (the repeat is not recorded). The entry is tagged "gate" and "synthetic":
    it is bookkeeping, not a trial of a strategy.
    """
    existing = _entries_for(REGISTRATION_NAME, config.config_hash)
    if existing:
        return existing[0]
    return runlog.log_run(
        REGISTRATION_NAME,
        params={
            "config_hash": config.config_hash,
            "config": config.to_dict(),
            "data_version": config.data_version,
        },
        seed=config.seed,
        tags=[GATE_TAG, SYNTHETIC_TAG],
        notes="pre-registered gate config: fixed before scoring, not a trial",
    )


def _trial_count(scope: TrialScope) -> int:
    """The ledger's trial count for `scope`, never counting the gate's own entries."""
    return runlog.trial_count(
        scope.name,
        include_tags=None if scope.include_tags is None else list(scope.include_tags),
        exclude_tags=[*scope.exclude_tags, GATE_TAG],
    )


def required_n_boot(n_families: int, q: float = 0.05) -> int:
    """Smallest draw count resolving BH at `q` across `n_families` families.

    The bootstrap p-value's smallest value is 1 / (n_boot + 1), and BH needs
    it to reach q / n_families (`search_fdr.bootstrap_family_pvalues`).
    """
    if not np.isfinite(q) or not 0 < q < 1:
        raise ValueError("q must be finite and in (0, 1)")
    return int(np.ceil(n_families / q)) - 1


def load_registered(path: str | Path) -> GateConfig:
    """A registered file's config (`scripts/gate_crsp_v1.json`).

    The file's `gate_config` is what `register` hashes, including its
    `decision_rule` (which column decides `accepted`).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GateConfig.from_dict(data["gate_config"])


def _checked_family(returns: pd.DataFrame, family: pd.Series) -> pd.Series:
    """`family` aligned to `returns`' columns; every column needs a label."""
    if not isinstance(returns, pd.DataFrame) or not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns must be a DataFrame indexed by date")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("returns' dates must be increasing")
    labels = family.reindex(returns.columns)
    if labels.isna().any():
        missing = labels.index[labels.isna()]
        raise ValueError(f"family is missing for {len(missing)} columns, e.g. {missing[0]!r}")
    return labels


def _checked_search(returns: pd.DataFrame, family: pd.Series, config: GateConfig) -> pd.Series:
    """The checks a run makes on its search-period input before it scores anything."""
    labels = _checked_family(returns, family)
    if returns.empty:
        raise ValueError("returns have no dates")
    last = returns.index.max()
    if last > pd.Timestamp(config.search_end):
        raise ValueError(
            f"returns run to {last.date()}, past search_end {config.search_end}: the gate "
            "takes the search period only"
        )
    th = config.thresholds
    n_families = labels.nunique()
    if th.stage1 == "bootstrap" and config.n_boot < required_n_boot(n_families, th.q1):
        raise ValueError(
            f"n_boot={config.n_boot} is too small for {n_families} families: the bootstrap "
            f"stage 1 needs n_boot + 1 >= families / q1 (n_boot >= "
            f"{required_n_boot(n_families, th.q1)}); register a config with more draws"
        )
    return labels


def _checked_authorizer(authorizer: object) -> str:
    """Who authorises this look at the holdout: a named person, never a default."""
    if not isinstance(authorizer, str) or not authorizer.strip():
        raise ValueError(
            "authorizer is required: name the person who authorises this look at the "
            "holdout (it is recorded with the look)"
        )
    return authorizer.strip()


def _checked_holdout(frame: object, ids: tuple, config: GateConfig) -> pd.DataFrame:
    """The provider's answer: exactly the requested columns, on holdout dates only.

    The look is already logged when this runs, so a bad answer leaves it
    spent; the messages say so.
    """
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("the holdout provider must return a DataFrame indexed by date")
    if not frame.columns.is_unique or set(frame.columns) != set(ids):
        raise ValueError(
            f"the holdout provider must return exactly the requested columns {list(ids)!r}, "
            f"got {list(frame.columns)!r}; the look is spent"
        )
    start, end = pd.Timestamp(config.holdout_start), pd.Timestamp(config.holdout_end)
    outside = (frame.index < start) | (frame.index > end)
    if outside.any():
        raise ValueError(
            f"the holdout provider returned {int(outside.sum())} dates outside the holdout "
            f"[{config.holdout_start}, {config.holdout_end}], e.g. "
            f"{frame.index[outside][0].date()}; the look is spent"
        )
    if not (frame.index.is_monotonic_increasing and frame.index.is_unique):
        raise ValueError("holdout dates must be strictly increasing; the look is spent")
    if np.isinf(frame.to_numpy(dtype=np.float64)).any():
        raise ValueError("holdout returns must be finite (NaN for missing); the look is spent")
    return frame[list(ids)]


def required_holdout_obs(config: GateConfig) -> int:
    """Returns a survivor needs inside the holdout: `min_holdout_coverage` of its
    business days, rounded up, and never fewer than `funnel.MIN_PERIOD_OBS`."""
    n_days = len(pd.bdate_range(config.holdout_start, config.holdout_end))
    return max(funnel.MIN_PERIOD_OBS, math.ceil(config.min_holdout_coverage * n_days))


def factors_frame_digest(frame: pd.DataFrame) -> str:
    """SHA-256 hex digest of a factor frame: its column names, dates and values.

    What a config registers as `factors_digest` and `run_gate` checks the
    frame it is given against. It reads the frame as passed, so register the
    digest of the search-period frame the gate will be handed.
    """
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in frame.columns]).encode("utf-8"))
    h.update(frame.index.to_numpy(dtype="datetime64[ns]").tobytes())
    h.update(np.ascontiguousarray(frame.to_numpy(dtype=np.float64)).tobytes())
    return h.hexdigest()


def _checked_stage3(
    config: GateConfig, factors: pd.DataFrame | None, returns: pd.DataFrame
) -> bool:
    """Whether stage 3 is measured; refuses a half-registered or mismatched setup.

    Runs before stage 1 and before any look.
    """
    digest, alpha3 = config.factors_digest, config.thresholds.alpha3
    if digest is None and alpha3 is None:
        if factors is not None:
            raise ValueError(
                "a factor frame was passed but the config registers none (factors_digest): "
                "register it, or pass factors=None"
            )
        return False
    if digest is None or alpha3 is None:
        raise ValueError(
            "stage 3 needs both factors_digest and thresholds.alpha3 registered; "
            f"this config has factors_digest={digest!r}, alpha3={alpha3!r}"
        )
    if not isinstance(factors, pd.DataFrame) or not isinstance(factors.index, pd.DatetimeIndex):
        raise ValueError(
            "this config registers a factor frame: pass it as factors=, indexed by date"
        )
    actual = factors_frame_digest(factors)
    if actual != digest:
        raise ValueError(
            f"the factor frame's digest {actual[:12]} is not the registered "
            f"factors_digest {digest[:12]}"
        )
    if factors.empty or factors.index.max() > pd.Timestamp(config.search_end):
        raise ValueError(
            f"factors must be non-empty and end by search_end {config.search_end}: "
            "stage 3 takes the search period only"
        )
    missing = [c for c in FF5_MOMENTUM_REGRESSORS if c not in factors.columns]
    if missing:
        raise ValueError(f"factors is missing columns {missing}")
    complete = factors[FF5_MOMENTUM_REGRESSORS].dropna().index
    absent = returns.index.difference(complete)
    if len(absent):
        raise ValueError(
            f"factors lack {len(absent)} of the {len(returns)} search dates (first: "
            f"{absent[0].date()}): stage 3 needs a complete factor row on each"
        )
    return True


def _factor_residuals(returns: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Each column's OLS residual on [1, factors], fitted on its own non-missing dates."""
    x_all = factors[FF5_MOMENTUM_REGRESSORS].reindex(returns.index)
    out = {}
    for name in returns.columns:
        y = returns[name].dropna()
        x = np.column_stack([np.ones(len(y)), x_all.loc[y.index].to_numpy(dtype=float)])
        coef, *_ = np.linalg.lstsq(x, y.to_numpy(dtype=float), rcond=None)
        out[name] = pd.Series(y.to_numpy(dtype=float) - x @ coef, index=y.index)
    return pd.DataFrame(out, index=returns.index)


def _stage3(
    search: pd.DataFrame,
    labels: pd.Series,
    best: pd.Series,
    tested: pd.Series,
    factors: pd.DataFrame,
    alpha3: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spanning alpha of each tested family's chosen variant, adjusted, then BH.

    `tested` flags the families to test (stage 2's survivors). The raw p is the
    chosen variant's one-sided alpha p. It is adjusted for the family's k
    variants (`search_adjusted_pvalue`, with the variants' average residual
    correlation as rho), then BH-adjusted across the families tested.

    The k adjustment is not stage 1's correction repeated. Stage 1 tests mean
    return and pays for picking the best of k on that. Stage 3 tests the chosen
    variant's alpha, and variants of one idea share their factor exposure, so
    picking the best Sharpe also picks a high alpha estimate: the raw p of the
    chosen variant is anti-conservative (about 31% pass at a nominal 10% in the
    testbed's null families). A variant that cannot be estimated gets p = 1 and
    still counts toward m. Returns the s3_* columns (NaN on untested families),
    with `s3_pass`, and the loadings.
    """
    names = best[tested]
    p, fit = _stage3_family_pvalues(search, labels, names, factors)
    cols = pd.DataFrame(index=best.index, columns=["s3_stat", "s3_alpha", "s3_t"], dtype=float)
    cols.loc[names.index, "s3_stat"] = bh_adjusted(p)
    cols.loc[names.index, "s3_alpha"] = fit["alpha"] * TRADING_DAYS
    cols.loc[names.index, "s3_t"] = fit["tstat"]
    cols["s3_pass"] = (cols["s3_stat"] <= alpha3).fillna(False).astype(bool)
    loadings = fit[spanning.BETA_COLUMNS].set_axis(FF5_MOMENTUM_REGRESSORS, axis=1)
    return cols, loadings


def _stage3_family_pvalues(
    search: pd.DataFrame, labels: pd.Series, names: pd.Series, factors: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    fit = spanning.factor_alpha(search[list(names)], factors, returns_are_excess=True)
    fit.index = names.index
    raw = fit["pvalue_greater"]
    ks, rhos = {}, {}
    for family in names.index:
        variants = labels.index[labels == family]
        ks[family] = len(variants)
        rho = 0.0
        if len(variants) > 1:
            avg = average_correlation(_factor_residuals(search[variants], factors))
            rho = float(np.clip(avg, 0.0, 1.0)) if np.isfinite(avg) else 0.0
        rhos[family] = rho
    usable = raw.dropna()
    adjusted = search_adjusted_pvalue(
        usable, pd.Series(ks)[usable.index], rho=pd.Series(rhos)[usable.index]
    )
    return adjusted.reindex(raw.index).fillna(1.0), fit


@dataclasses.dataclass(frozen=True)
class _Screened:
    registration: list
    labels: pd.Series
    stats: pd.DataFrame
    stages: pd.DataFrame
    s3: pd.DataFrame | None
    loadings: pd.DataFrame
    n_trials: int


def _screen(config: GateConfig, returns: pd.DataFrame, family: pd.Series, factors) -> _Screened:
    decision_rule = config.decision_rule
    if decision_rule.rule == "baseline" and config.thresholds.stage1 != "bootstrap":
        raise ValueError(
            "the baseline decides on the bootstrap family p-values: register stage1='bootstrap' "
            f"(this config has {config.thresholds.stage1!r})"
        )
    h = config.config_hash
    registration = _entries_for(REGISTRATION_NAME, h)
    if not registration:
        raise GateNotRegistered(f"gate config {h[:12]} is not registered; call register first")
    labels = _checked_search(returns, family, config)
    measured = _checked_stage3(config, factors, returns)
    th = config.thresholds
    n_trials = _trial_count(config.trial_scope)
    if n_trials < returns.shape[1]:
        raise ValueError(
            f"the ledger has {n_trials} trials in scope but {returns.shape[1]} variants were "
            "scored: log every trial before gating"
        )
    stats = funnel.family_statistics(
        returns,
        labels,
        search_end=config.search_end,
        n_boot=config.n_boot,
        seed=config.seed,
        q=th.q1,
    )["reuse"]
    stages = funnel.screen(stats, th)
    s3 = None
    loadings = pd.DataFrame()
    if measured:
        s3, loadings = _stage3(returns, labels, stats["best"], stages["stage2"], factors, th.alpha3)
        stages["stage3"] = stages["stage2"] & s3.pop("s3_pass")
    return _Screened(registration, labels, stats, stages, s3, loadings, n_trials)


def stage3_survivors(
    config: GateConfig,
    returns: pd.DataFrame,
    family: pd.Series,
    *,
    factors: pd.DataFrame | None = None,
) -> tuple[str, ...]:
    """The chosen variants that would reach stage 4, sorted: what a holdout
    protocol must name before `run_gate` may open the holdout. Opens and logs
    nothing; raises as `run_gate` does for an unregistered config, bad inputs or
    too few ledger trials."""
    screened = _screen(config, returns, family, factors)
    chosen = screened.stats["best"].where(screened.stages["stage3"])
    return tuple(sorted(str(b) for b in chosen.dropna()))


def reaches_real_holdout(config: GateConfig) -> bool:
    """True when a look under `config` would open the real holdout: its data is
    not "synthetic" and its holdout reaches `HOLDOUT_OPENS`. Such a look needs an
    authorized protocol of `holdout_authority.REAL_DATASET`; any other look must
    not use one."""
    return (
        config.data_version != SYNTHETIC_DATA_VERSION
        and pd.Timestamp(config.holdout_end).date() >= HOLDOUT_OPENS
    )


def _check_protocol(config: GateConfig, protocol, ids: tuple, synthetic_root, holdout) -> None:
    real = reaches_real_holdout(config)
    if not ids:
        return
    if protocol is None:
        if real:
            raise holdout_authority.HoldoutSealed(
                "a real-data gate opens the holdout only under an authorized protocol "
                "(holdout_authority); none was given"
            )
        _check_provider(holdout, 3)
        return
    row = protocol.payload
    if (row["dataset"] == holdout_authority.REAL_DATASET) != real:
        raise holdout_authority.HoldoutSealed(
            f"the protocol's dataset {row['dataset']!r} does not match this config: the real "
            "dataset's protocol is for, and only for, a non-synthetic look at 2021 onwards"
        )
    if real and holdout_authority.real_look_spent():
        raise holdout_authority.HoldoutSpent("the ledger already holds the real holdout's one look")
    _check_provider(holdout, 4)
    holdout_authority.require_authorized(
        protocol,
        config_hash=config.config_hash,
        generator_id=config.generator,
        synthetic_root=synthetic_root,
    )
    if row["period"] != [config.holdout_start, config.holdout_end]:
        raise holdout_authority.HoldoutSealed(
            f"the protocol's period {row['period']} is not the registered holdout "
            f"[{config.holdout_start}, {config.holdout_end}]"
        )
    if sorted(str(b) for b in ids) != row["candidate_ids"]:
        raise holdout_authority.HoldoutSealed(
            "the stage-3 survivors are not the protocol's candidates; nothing was opened"
        )


def _check_provider(holdout, n_args: int) -> None:
    try:
        inspect.signature(holdout).bind(*range(n_args))
    except TypeError as exc:
        raise TypeError(
            f"the holdout provider must take {n_args} arguments here ({exc}); nothing was opened"
        ) from exc


def run_gate(
    config: GateConfig,
    returns: pd.DataFrame,
    family: pd.Series,
    *,
    holdout: HoldoutProvider,
    authorizer: str,
    factors: pd.DataFrame | None = None,
    protocol: holdout_authority.FinalHoldoutProtocol | None = None,
    synthetic_root: str | Path | None = None,
) -> GateResult:
    """Run the registered gate once.

    Args:
        config: a config registered with `register`.
        returns: dates x variants (a `FunnelInput.returns`), the search period
            only: a date after `search_end` raises.
        family: hypothesis family per variant column.
        holdout: stage 4's source of holdout returns (`HoldoutProvider`):
            called at most once, after the look is logged, with the stage-3
            survivors' chosen variants and (holdout_start, holdout_end). Not
            called when nothing reaches stage 4.
        authorizer: who authorises the look at the holdout; required, recorded
            in the look entry.
        factors: stage 3's daily FF5 + Momentum frame (`data.load_ff5_momentum`)
            cut to the search period; required exactly when the config
            registers `factors_digest` and `thresholds.alpha3`. Its digest
            (`factors_frame_digest`) must be the registered one, and it must
            hold a complete row on every date of `returns`.
        protocol: the holdout's frozen protocol (`holdout_authority`),
            authorized by a person, naming exactly the stage-3 survivors'
            chosen variants (`stage3_survivors`) over the registered holdout.
            Required whenever a survivor reaches stage 4 of a config whose
            `data_version` is not "synthetic" and whose holdout reaches
            `HOLDOUT_OPENS`; such a protocol must be the real dataset's. With
            it, the holdout is opened through `holdout_authority.open_once`,
            which spends the dataset's
            one look, and the provider is called with the look's access as a
            fourth argument. `synthetic_root` is a synthetic protocol's store.
        (The config's `decision_rule` decides `accepted`: the baseline is BH
        on the stage-1 bootstrap p-values at its q; the funnel is every
        stage passing. The other is reported (`funnel_pass`, the stage
        columns). It is in the config hash, and recorded in the look entry
        and the header.)

    Raises:
        ValueError: no authorizer, bad inputs, returns past `search_end`, too
            few bootstrap draws, a factor frame that is missing, unregistered,
            not the registered digest, past `search_end` or lacking a search
            date, a half-registered stage 3, or fewer ledger trials in scope
            than variants in `returns`
            (an unlogged search). All raised before the holdout is opened.
        GateNotRegistered: no registration entry has this config's hash.
        HoldoutAlreadyOpened: the holdout was looked at under this hash.
        LookupError: from `runlog.trial_count`, when the scope matches nothing.
        holdout_authority.HoldoutSealed: a protocol that is missing on real
            data, unauthorized, for another config, dataset or period, or
            naming other candidates; raised before the look is logged.
        holdout_authority.HoldoutSpent: the dataset's look was already spent.
    """
    authorizer = _checked_authorizer(authorizer)
    decision_rule = config.decision_rule
    h = config.config_hash
    if _entries_for(LOOK_NAME, h):
        raise HoldoutAlreadyOpened(f"the holdout was already opened under gate config {h[:12]}")
    screened = _screen(config, returns, family, factors)
    registration, labels, stats = screened.registration, screened.labels, screened.stats
    stages, s3, loadings, n_trials = (
        screened.stages,
        screened.s3,
        screened.loadings,
        screened.n_trials,
    )
    th = config.thresholds
    search = returns
    p1 = funnel.stage1_pvalues(stats, th.stage1)
    avg_corr = average_correlation(search) if search.shape[1] > 1 else float("nan")
    # Graded scores and batch diagnostics read only the search period, so they
    # are computed before the look (a failure here doesn't spend it).
    graded = grading.graded_scores(search, stats["best"], p1, n_trials, avg_corr, config.seed)
    batch_pbo = grading.pbo(search)

    # The look: logged before the provider is asked for anything.
    chosen = stats["best"].where(stages["stage3"])
    ids = tuple(chosen.dropna())
    _check_protocol(config, protocol, ids, synthetic_root, holdout)
    runlog.log_run(
        LOOK_NAME,
        params={
            "config_hash": h,
            "generator": config.generator,
            "data_version": config.data_version,
            "authorizer": authorizer,
            "decision_rule": dataclasses.asdict(decision_rule),
            "candidates": [str(b) for b in ids],
            "holdout_protocol": None if protocol is None else protocol.id,
        },
        seed=config.seed,
        tags=[GATE_TAG, SYNTHETIC_TAG],
        notes="stage 4 opens the holdout under this config; it may not be opened again",
    )
    if ids:
        start, end = pd.Timestamp(config.holdout_start), pd.Timestamp(config.holdout_end)
        if protocol is None:
            frame = holdout(ids, start, end)
        else:
            with holdout_authority.open_once(
                protocol,
                candidates=[str(b) for b in ids],
                start=config.holdout_start,
                end=config.holdout_end,
                synthetic_root=synthetic_root,
            ) as access:
                frame = holdout(ids, start, end, access)
        ho_returns = _checked_holdout(frame, ids, config)
    else:
        ho_returns = pd.DataFrame(index=pd.DatetimeIndex([]))
    # Every stage-3 survivor reaches stage 4. One whose chosen variant has too
    # few holdout returns (`required_holdout_obs`: none, or a sliver of the
    # window) is not tested: it fails, and stays in the family at p = 1.
    alive = stages["stage3"]
    ho_n_obs = pd.Series(
        {f: float(ho_returns[b].notna().sum()) for f, b in chosen.dropna().items()}, dtype=float
    )
    covered = (ho_n_obs >= required_holdout_obs(config)).reindex(stages.index, fill_value=False)
    tested = stats["best"].where(alive & covered)
    ho = funnel.holdout_statistics(ho_returns, tested)
    for column in ho.columns:
        stats[column] = ho[column]
    s4 = alive & funnel._final_gate(stats, alive, th, covered=covered)
    ho_mean = pd.Series({f: ho_returns[b].mean() for f, b in tested.dropna().items()}, dtype=float)

    card = pd.DataFrame(index=stats.index)
    card["best"] = stats["best"]
    card["k"] = labels.value_counts().reindex(card.index)
    card["generator"] = config.generator
    card["s1_stat"] = bh_adjusted(p1)
    card["s1_threshold"] = th.q1
    card["s1_pass"] = stages["stage1"]
    card["s2_stat"] = stats["p2"]
    card["s2_threshold"] = th.alpha2
    card["s2_pass"] = stages["stage2"]
    # Unmeasured: stage 3 passes stage 2's survivors. Measured: BH-adjusted
    # spanning p against alpha3 on the stage-2 survivors (other rows NaN).
    card["s3_stat"] = np.nan if s3 is None else s3["s3_stat"]
    card["s3_threshold"] = np.nan if s3 is None else th.alpha3
    card["s3_pass"] = stages["stage3"]
    card["s3_measured"] = False if s3 is None else stages["stage2"]
    card["s3_alpha"] = np.nan if s3 is None else s3["s3_alpha"]
    card["s3_t"] = np.nan if s3 is None else s3["s3_t"]
    card["s4_stat"] = grading.stage4_stat(stats, alive, th)
    card["s4_threshold"] = th.q4 if th.final == "bh" else th.d4
    card["s4_pass"] = s4
    funnel_pass = stages["stage1"] & stages["stage2"] & stages["stage3"] & s4
    if decision_rule.rule == "baseline":
        accepted_rows = card["s1_stat"] <= decision_rule.q  # BH-adjusted p; NaN is False
    else:
        accepted_rows = funnel_pass
    card["accepted"] = accepted_rows.astype(bool)
    card["funnel_pass"] = funnel_pass
    for column in graded.columns:
        card[column] = graded[column]
    card["ho_sharpe"] = stats["ho_sharpe"]
    card["ho_p"] = stats["ho_p"]
    card["ho_psr"] = 1.0 - stats["ho_p"]  # sharpe_test: pvalue_greater = 1 - psr
    card["ho_n_obs"] = ho_n_obs.reindex(card.index)  # every survivor, tested or not
    card["is_mean"] = [search[b].mean() for b in card["best"]]
    card["ho_mean"] = ho_mean.reindex(card.index)
    card["scale"] = [search[b].std() for b in card["best"]]
    card["expected_mean"] = grading.expected_mean(card).where(card["accepted"])
    card.index.name = "family"
    card = card[list(SCORECARD_COLUMNS)]

    header = GateHeader(
        config_hash=h,
        registered_utc=registration[0]["ts_utc"],
        generator=config.generator,
        data_version=config.data_version,
        factors_digest=config.factors_digest,
        thresholds=th,
        n_boot=config.n_boot,
        seed=config.seed,
        trial_scope=config.trial_scope,
        search_end=config.search_end,
        holdout_start=config.holdout_start,
        holdout_end=config.holdout_end,
        trial_count=n_trials,
        n_families=len(card),
        n_variants=returns.shape[1],
        n_search_obs=len(search),
        n_holdout_obs=int(ho_returns.notna().any(axis=1).sum()),
        search_fdr_estimate=grading.search_fdr_estimate(p1, stages["stage1"]),
        pbo=batch_pbo,
        avg_correlation=float(avg_corr),
        min_holdout_coverage=config.min_holdout_coverage,
        min_holdout_obs=required_holdout_obs(config),
        decision_rule=decision_rule,
    )
    accepted = tuple(card.index[card["accepted"]])
    return GateResult(card, header, accepted, loadings)
