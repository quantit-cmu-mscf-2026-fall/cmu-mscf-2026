"""The frozen gate thresholds and the envelope of structures they hold for.

`docs/validation/framework.md` ("Registered thresholds: frozen for every
run"): the thresholds are calibrated once, over an envelope of measured
structures, and every run inside the envelope is judged with them unchanged.
`load_frozen` reads that registration (`scripts/gate_frozen.json`): the
thresholds, the decision rule, the stage-4 coverage guard and the envelope's
bounds. `Envelope.violations` compares a run's structure
(`capstone.structure.factor_structure`) with the bounds; `check` measures and
compares, and an empty list means the run is inside.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from capstone import gate
from capstone.funnel import Thresholds
from capstone.structure import factor_structure

__all__ = [
    "FROZEN_SHA256",
    "Envelope",
    "FrozenGate",
    "OutsideEnvelope",
    "check",
    "load_frozen",
]

FROZEN_SHA256 = "fe61c13dd3f3f2296431ef2b055057456414f53e82c10664ce44b41d9188a460"
"""sha256 of `scripts/gate_frozen.json` as registered: a real look is scored only
under a frozen file with these bytes, so changing the file means changing this too."""


class OutsideEnvelope(ValueError):
    """A run's structure lies outside the envelope its thresholds were calibrated on."""


@dataclass(frozen=True)
class Envelope:
    """Bounds on a run's measured structure, each inclusive. Correlations are
    `measure`'s pooled pair means on the factor residuals; the AR(1),
    kurtosis, squared-return AR(1) and idle share are medians across variants;
    R^2 is the median across variants of the factor fit."""

    families: tuple[int, int]
    variants_per_family: tuple[int, int]
    within_family_corr: tuple[float, float]
    max_across_family_corr: float
    max_ar1_median: float
    max_excess_kurtosis_median: float
    max_squared_ar1_median: float
    r2_median: tuple[float, float]
    max_idle_share_median: float

    @classmethod
    def from_dict(cls, d: dict) -> Envelope:
        names = {f.name for f in fields(cls)}
        if set(d) != names:
            raise ValueError(f"envelope keys must be {sorted(names)}, got {sorted(d)}")
        pairs = ("families", "variants_per_family", "within_family_corr", "r2_median")
        return cls(**{k: tuple(v) if k in pairs else v for k, v in d.items()})

    def violations(self, structure: dict, family: pd.Series | None = None) -> list[str]:
        """Each bound `structure` breaks. With `family` (one label per variant the
        gate tests), the family count and sizes are its; otherwise the
        structure's, which count only the variants it could fit."""
        rs = structure["residual_structure"]
        if family is None:
            n_families, k = rs["n_families"], rs["variants_per_family"]
        else:
            sizes = family.value_counts()
            n_families, k = int(sizes.size), [int(v) for v in sizes]
        inf = math.inf
        bounds = [
            ("families", n_families, self.families),
            ("fewest variants in a family", min(k), (self.variants_per_family[0], inf)),
            ("most variants in a family", max(k), (-inf, self.variants_per_family[1])),
            (
                "within-family residual correlation",
                rs["within_family_corr"],
                self.within_family_corr,
            ),
            (
                "across-family residual correlation",
                rs["across_family_corr"],
                (-inf, self.max_across_family_corr),
            ),
            ("median residual AR(1)", rs["ar1"]["median"], (-inf, self.max_ar1_median)),
            (
                "median residual excess kurtosis",
                rs["excess_kurtosis"]["median"],
                (-inf, self.max_excess_kurtosis_median),
            ),
            (
                "median squared-return AR(1)",
                rs["squared_ar1"]["median"],
                (-inf, self.max_squared_ar1_median),
            ),
            ("median factor R^2", structure["r2_median"], self.r2_median),
            ("median idle share", rs["idle_share"]["median"], (-inf, self.max_idle_share_median)),
        ]
        return [
            f"{name} {value:.4g} is outside [{lo:.4g}, {hi:.4g}]"
            for name, value, (lo, hi) in bounds
            if not lo <= value <= hi
        ]


@dataclass(frozen=True)
class FrozenGate:
    """The frozen registration: thresholds, decision rule, coverage guard, the
    fewest bootstrap draws stage 1 may use, and the envelope."""

    thresholds: Thresholds
    decision_rule: gate.DecisionRule
    min_holdout_coverage: float
    min_n_boot: int
    envelope: Envelope


def load_frozen(path: str | Path) -> FrozenGate:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return FrozenGate(
        thresholds=Thresholds(**d["thresholds"]),
        decision_rule=gate.DecisionRule(**d["decision_rule"]),
        min_holdout_coverage=float(d["min_holdout_coverage"]),
        min_n_boot=int(d["min_n_boot"]),
        envelope=Envelope.from_dict(d["envelope"]),
    )


def check(
    returns: pd.DataFrame, family: pd.Series, factors: pd.DataFrame, envelope: Envelope
) -> tuple[dict | None, list[str]]:
    """The run's measured structure and its violations of `envelope` (none:
    inside), the family count and sizes taken from `family`. A run too short to
    measure is one violation, with no structure."""
    try:
        structure = factor_structure(returns, family, factors)
    except ValueError as exc:
        return None, [f"structure not measurable: {exc}"]
    return structure, envelope.violations(structure, family)
