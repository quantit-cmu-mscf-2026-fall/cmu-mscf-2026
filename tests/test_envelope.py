from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from capstone import envelope
from capstone.data import FF5_MOMENTUM_COLUMNS, FF5_MOMENTUM_REGRESSORS
from capstone.funnel import Thresholds

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FROZEN = SCRIPTS / "gate_frozen.json"
RUNS = ["factor_structure_crsp_v1.json", "factor_structure_crsp_v3_50p_pre377.json"]


def structure(name: str) -> dict:
    return json.loads((SCRIPTS / name).read_text(encoding="utf-8"))


def test_the_frozen_file_holds_the_registered_set():
    frozen = envelope.load_frozen(FROZEN)
    assert frozen.thresholds == Thresholds(stage1="bootstrap", q1=0.3, q4=0.7, alpha3=0.05)
    assert frozen.decision_rule.rule == "funnel"
    assert frozen.min_holdout_coverage == 0.5
    assert frozen.min_n_boot == 1999


@pytest.mark.parametrize("name", RUNS)
def test_both_measured_runs_lie_inside_the_envelope(name):
    assert envelope.load_frozen(FROZEN).envelope.violations(structure(name)) == []


@pytest.mark.parametrize(
    ("path", "value", "says"),
    [
        (("residual_structure", "n_families"), 120, "families"),
        (("residual_structure", "variants_per_family"), [3, 24], "fewest variants"),
        (("residual_structure", "variants_per_family"), [12, 600], "most variants"),
        (("residual_structure", "within_family_corr"), 0.2, "within-family"),
        (("residual_structure", "across_family_corr"), 0.1, "across-family"),
        (("residual_structure", "ar1"), {"median": 0.3}, "AR(1)"),
        (("residual_structure", "excess_kurtosis"), {"median": 20.0}, "kurtosis"),
        (("residual_structure", "squared_ar1"), {"median": 0.4}, "squared-return"),
        (("r2_median",), 0.9, "R^2"),
        (("residual_structure", "idle_share"), {"median": 0.2}, "idle share"),
        (("r2_median",), float("nan"), "R^2"),
    ],
)
def test_a_run_past_any_bound_is_outside(path, value, says):
    measured = structure(RUNS[0])
    target = measured
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    (violation,) = envelope.load_frozen(FROZEN).envelope.violations(measured)
    assert says in violation


def test_an_envelope_with_a_missing_or_extra_bound_is_refused():
    bounds = json.loads(FROZEN.read_text(encoding="utf-8"))["envelope"]
    with pytest.raises(ValueError, match="envelope keys"):
        envelope.Envelope.from_dict({k: v for k, v in bounds.items() if k != "families"})
    with pytest.raises(ValueError, match="envelope keys"):
        envelope.Envelope.from_dict(bounds | {"t_df": 5})


def test_a_run_too_short_to_measure_is_outside_with_no_structure():
    dates = pd.bdate_range("2019-01-01", periods=100)
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0, 0.01, (100, 4)), index=dates, columns=list("abcd"))
    family = pd.Series(["x", "x", "y", "y"], index=returns.columns)
    factors = pd.DataFrame(
        rng.normal(0, 0.01, (100, len(FF5_MOMENTUM_COLUMNS))),
        index=dates,
        columns=FF5_MOMENTUM_COLUMNS,
    )
    measured, violations = envelope.check(
        returns,
        family,
        factors[FF5_MOMENTUM_REGRESSORS + ["RF"]],
        envelope.load_frozen(FROZEN).envelope,
    )
    assert measured is None and violations == [
        "structure not measurable: no variant has 252 dates with a return and a complete factor row"
    ]


def test_the_family_count_and_sizes_are_the_gates_not_the_fitted_ones():
    measured = structure(RUNS[1])  # crsp-v3-50p: 92 fitted families
    bounds = envelope.load_frozen(FROZEN).envelope
    assert bounds.violations(measured) == []
    gate_family = pd.Series([f"h{i}" for i in range(93) for _ in range(6)])
    (violation,) = bounds.violations(measured, gate_family)
    assert violation.startswith("families 93 is outside")
    big = pd.Series(["big"] * 301 + [f"h{i}" for i in range(20) for _ in range(6)])
    assert bounds.violations(measured, big) == [
        "most variants in a family 301 is outside [-inf, 300]"
    ]
