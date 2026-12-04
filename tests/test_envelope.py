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
RUNS = [
    "factor_structure_crsp_v1.json",
    "factor_structure_crsp_v3_50p.json",
    "factor_structure_crsp_v3_50p_pre377.json",
]


def structure(name: str) -> dict:
    return json.loads((SCRIPTS / name).read_text(encoding="utf-8"))


def test_the_frozen_file_holds_the_registered_set():
    frozen = envelope.load_frozen(FROZEN)
    assert frozen.thresholds == Thresholds(stage1="bootstrap", q1=0.2, q4=0.5, alpha3=0.05)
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


def _load_bounds_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("envelope_bounds", SCRIPTS / "envelope_bounds.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_cell(**changes):
    return {
        "name": "small",
        "factor_structure": "scripts/factor_structure_crsp_v1.json",
        "variants": [6, 6, 8],
        "within_corr": 0.5,
        "across_corr": 0.04,
        "ar1": 0.05,
        "t_df": None,
        "garch": None,
        "search_years": 3,
        "holdout_years": 1,
        "n_boot": 99,
        "factor_draw": "normal",
        "seeds": [0, 1],
    } | changes


def test_a_simulated_world_is_measured_as_a_real_run_is():
    eb = _load_bounds_script()
    low, high = (eb.cell_statistics(small_cell(within_corr=c), seeds=2) for c in (0.3, 0.8))
    assert (low["families"], low["fewest_variants"], low["most_variants"]) == (3, 6, 8)
    assert low["within_family_corr"] < high["within_family_corr"]
    assert 0 < low["r2_median"] < 1 and low["idle_share_median"] == 0


def test_the_bounds_span_the_cells_and_load_as_an_envelope():
    eb = _load_bounds_script()
    row = dict(
        families=15,
        fewest_variants=12,
        most_variants=300,
        within_family_corr=0.4,
        across_family_corr=0.03,
        ar1_median=0.05,
        excess_kurtosis_median=7.0,
        squared_ar1_median=0.25,
        r2_median=0.4,
        idle_share_median=0.0,
    )
    other = row | dict(
        families=92, fewest_variants=6, most_variants=138, within_family_corr=0.7, r2_median=0.2
    )
    got = eb.bounds([row, other])
    assert got["families"] == [15, 92] and got["variants_per_family"] == [6, 300]
    assert got["within_family_corr"] == [0.4, 0.7] and got["r2_median"] == [0.2, 0.4]
    assert envelope.Envelope.from_dict(got).families == (15, 92)
