from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from capstone import gate, power
from capstone import stage3_power as s3p
from capstone.calibration import run_baseline
from capstone.data import FF5_MOMENTUM_COLUMNS, FF5_MOMENTUM_REGRESSORS
from capstone.funnel import Thresholds, run_funnel, screen

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
K = len(FF5_MOMENTUM_REGRESSORS)
TH = Thresholds(stage1="bootstrap", q1=0.2, q4=0.5)
LARGE_MARKET_PREMIUM = 1.2e-3


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_spec(within_corr=0.6, ar1=0.1, families=10, variants=6):
    return power.PowerSpec.from_years(
        search_years=8,
        holdout_years=2,
        variants=[variants] * families,
        within_corr=within_corr,
        across_corr=0.02,
        ar1=ar1,
        t_df=None,
        garch=None,
        n_boot=199,
        thresholds=Thresholds(stage1="bootstrap"),
    )


def structure(loading=0.0, premium=0.0, spread=0.0):
    mean = np.zeros(K)
    mean[0] = premium
    loadings = np.zeros((3, K))
    loadings[:, 0] = loading
    return s3p.FactorStructure(loadings, np.full(K, spread), mean, np.eye(K) * 1e-4, 0.01)


def without_naive(stats: pd.DataFrame) -> pd.DataFrame:
    return stats.drop(columns=[c for c in stats if c == "naive_pass" or c.startswith("nv_")])


def stage3(side, factors, stats, returns, th=TH):
    tested = screen(stats, th)["stage2"]
    return s3p.stage3_pvalues(
        returns, side.fs.family, stats, tested, factors, side.kwargs["search_end"]
    )


def test_a_world_without_exposure_is_the_power_modules_null_world():
    spec = small_spec()
    side, _ = s3p.exposed_side(spec, structure(), seed=1)
    pd.testing.assert_frame_equal(
        without_naive(side.stats), without_naive(power.null_side(spec, 1).stats)
    )


def test_stage_3_passed_through_is_the_funnel():
    side, _ = s3p.exposed_side(small_spec(), structure(loading=0.5, premium=4e-4), seed=2)
    got = s3p.accepted_with_stage3(side.stats, TH, None, None)
    pd.testing.assert_series_equal(got, run_funnel(side.stats, TH)["stage4"], check_names=False)


def test_factor_only_families_pass_the_baseline_and_fail_stage_3():
    side, factors = s3p.exposed_side(
        small_spec(), structure(loading=1.0, premium=LARGE_MARKET_PREMIUM), seed=3
    )
    assert run_baseline(side.stats, q=0.05, stage1="bootstrap").sum() >= 8
    p3 = stage3(side, factors, side.stats, side.fs.returns)
    assert int((p3 <= 0.10).sum()) == 0


def test_planted_alpha_passes_stage_3_on_an_exposed_world():
    side, factors = s3p.exposed_side(
        small_spec(), structure(loading=1.0, premium=LARGE_MARKET_PREMIUM), seed=4
    )
    targets = list(side.stats.index[:2])
    stats = power.planted_side(side, targets, 1.5)
    p3 = stage3(side, factors, stats, s3p.planted_returns(side, targets, 1.5))
    assert (p3.reindex(targets) <= 0.10).all()


@pytest.mark.parametrize(("within_corr", "ar1"), [(0.02, 0.0), (0.9, 0.0), (0.6, 0.3)])
def test_stage_3s_familywise_rate_on_complete_null_worlds_is_at_most_its_level(within_corr, ar1):
    level, hits = 0.10, []
    for seed in range(60):
        spec = small_spec(within_corr=within_corr, ar1=ar1)
        st = structure(loading=0.8, premium=4e-4, spread=0.2)
        side, factors = s3p.exposed_side(spec, st, seed)
        tested = pd.Series(True, index=side.stats.index)
        p3 = s3p.stage3_pvalues(
            side.fs.returns, side.fs.family, side.stats, tested, factors, side.kwargs["search_end"]
        )
        hits.append(bool((p3 <= level).any()))
    assert np.mean(hits) <= level + 3 * np.sqrt(level * (1 - level) / len(hits)), hits


def test_a_familys_stage_3_p_does_not_depend_on_the_other_families_tested():
    side, factors = s3p.exposed_side(small_spec(), structure(loading=0.8, premium=4e-4), seed=5)
    returns, family, best = side.fs.returns, side.fs.family, side.stats["best"]
    end = side.kwargs["search_end"]
    everyone = s3p.family_stage3_pvalues(returns, family, best, factors, end)
    some = s3p.family_stage3_pvalues(returns, family, best.iloc[[1, 4]], factors, end)
    pd.testing.assert_series_equal(some, everyone.iloc[[1, 4]])
    tested = pd.Series(False, index=best.index)
    tested.iloc[[0, 2, 3, 7]] = True
    cols, _ = gate._stage3(returns.loc[:end], family, best, tested, factors.loc[:end], alpha3=0.1)
    pd.testing.assert_series_equal(
        s3p.stage3_bh(everyone, tested), cols["s3_stat"], check_names=False
    )


def test_the_block_bootstrap_resamples_whole_rows_of_the_factor_history():
    st = structure()
    history = pd.DataFrame(
        np.arange(400 * K, dtype=float).reshape(400, K), columns=FF5_MOMENTUM_REGRESSORS
    )
    dates = pd.bdate_range("1990-01-01", periods=2000)
    got = s3p.simulate_factors(st, dates, seed=0, history=history)
    rows = got[FF5_MOMENTUM_REGRESSORS].to_numpy()[:, 0] / K
    np.testing.assert_array_equal(
        got[FF5_MOMENTUM_REGRESSORS].to_numpy(), history.to_numpy()[rows.astype(int)]
    )
    runs = np.mean(np.diff(rows) % len(history) == 1)
    assert 1 - 3 / s3p.MEAN_BLOCK_DAYS < runs < 1
    assert (got["RF"] == 0).all()
    again = s3p.simulate_factors(st, dates, seed=0, history=history)
    pd.testing.assert_frame_equal(got, again)


def test_scaling_the_loadings_scales_them_and_their_spread():
    st = structure(loading=0.5, spread=0.1).with_loadings_scaled(2.0)
    assert st.family_loadings[0, 0] == 1.0 and st.within_std[0] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        st.with_loadings_scaled(0.0)


def test_the_loadings_are_rescaled_to_the_worlds_residual_volatility():
    st = s3p.FactorStructure(np.ones((1, K)), np.zeros(K), np.zeros(K), np.eye(K), 0.02)
    family = pd.Series(["a", "a", "b"], index=["a0", "a1", "b0"])
    got = s3p._loadings(st, family, seed=0)
    np.testing.assert_allclose(got, np.full((3, K), power.VOL / 0.02))


@pytest.mark.parametrize(
    "bad",
    [
        {"family_loadings": np.zeros((0, K))},
        {"within_std": -np.ones(K)},
        {"daily_factor_cov": -np.eye(K)},
        {"median_daily_resid_vol": 0.0},
        {"daily_factor_mean": np.zeros(K - 1)},
    ],
)
def test_a_malformed_structure_is_refused(bad):
    good = dict(
        family_loadings=np.zeros((2, K)),
        within_std=np.zeros(K),
        daily_factor_mean=np.zeros(K),
        daily_factor_cov=np.eye(K),
        median_daily_resid_vol=0.01,
    )
    with pytest.raises(ValueError):
        s3p.FactorStructure(**(good | bad))


def synthetic_run(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1995-01-02", periods=n)
    factors = pd.DataFrame(
        rng.normal(0, 0.01, (n, len(FF5_MOMENTUM_COLUMNS))),
        index=dates,
        columns=FF5_MOMENTUM_COLUMNS,
    )
    true = {"h0": np.array([0.8, 0, 0, 0, 0, 0.3]), "h1": np.array([0, -0.5, 0.4, 0, 0, 0])}
    cols, family = {}, {}
    for h, beta in true.items():
        for j in range(5):
            name = f"{h}_v{j}"
            cols[name] = factors[FF5_MOMENTUM_REGRESSORS].to_numpy() @ beta + rng.normal(
                0, 0.005, n
            )
            family[name] = h
    return pd.DataFrame(cols, index=dates), pd.Series(family), factors, true


def test_the_measurement_recovers_known_loadings_and_reads_no_intercept():
    mfs = load_script("measure_factor_structure")
    returns, family, factors, true = synthetic_run()
    out = mfs.factor_structure(returns, family, factors)
    for h, beta in true.items():
        got = np.array([out["family_loadings"][h][n] for n in FF5_MOMENTUM_REGRESSORS])
        np.testing.assert_allclose(got, beta, atol=0.03)
    assert out["resid_vol_median"] == pytest.approx(0.005, rel=0.1)
    text = json.dumps(out)
    assert "alpha" not in text and "intercept" not in text and "sharpe" not in text.lower()
    st = s3p.FactorStructure.from_dict(json.loads(text))
    assert st.family_loadings.shape == (2, K)


def test_a_variant_that_never_trades_is_left_out_of_the_measurement():
    mfs = load_script("measure_factor_structure")
    returns, family, factors, _ = synthetic_run()
    returns["h1_v0"] = 0.0
    fits, residuals = mfs.factor_fits(returns, factors)
    assert "h1_v0" not in fits.index and "h1_v0" not in residuals
    assert mfs.factor_structure(returns, family, factors)["n_variants_dropped"] == 1


def test_a_run_too_short_to_fit_any_variant_is_refused():
    mfs = load_script("measure_factor_structure")
    returns, family, factors, _ = synthetic_run(n=200)
    with pytest.raises(ValueError, match="no variant"):
        mfs.factor_structure(returns, family, factors)


def test_one_seed_counts_a_factor_only_acceptance_as_false(tmp_path):
    cs3 = load_script("calibrate_stage3")
    path = tmp_path / "structure.json"
    st = {
        "family_loadings": {"x": dict.fromkeys(FF5_MOMENTUM_REGRESSORS, 0.0) | {"Mkt-RF": 1.0}},
        "within_family_loading_std": dict.fromkeys(FF5_MOMENTUM_REGRESSORS, 0.0),
        "factor_mean": dict.fromkeys(FF5_MOMENTUM_REGRESSORS, 0.0)
        | {"Mkt-RF": LARGE_MARKET_PREMIUM},
        "factor_cov": (np.eye(K) * 1e-4).tolist(),
        "resid_vol_median": 0.01,
    }
    path.write_text(json.dumps(st), encoding="utf-8")
    p = {
        "variants": [6] * 8,
        "within_corr": 0.6,
        "across_corr": 0.02,
        "ar1": 0.1,
        "t_df": None,
        "garch": None,
        "search_years": 8,
        "holdout_years": 2,
        "n_boot": 199,
        "n_real": [0],
        "sharpe_real": [1.0],
        "sweep": {"q1": [0.2], "q4": [0.5], "alpha3": [0.1]},
        "baseline_q": [0.05],
        "factor_structure": str(path),
    }
    (world,) = cs3.cells(p)
    rows = pd.DataFrame(cs3.one_seed((world, 0))).set_index("rule")
    passed_through = rows.loc["funnel q1=0.2 q4=0.5 alpha3=none", "false"]
    baseline = rows.loc["baseline q=0.05", "false"]
    assert baseline >= 6
    assert passed_through >= 6
    assert rows.loc["funnel q1=0.2 q4=0.5 alpha3=0.1", "false"] <= 1 < passed_through
    assert rows.loc["baseline+stage3 q=0.05 alpha3=0.1", "false"] <= 1 < baseline
    assert set(rows["world"]) == {"default"}


def test_each_cell_overrides_the_shared_parameters():
    cs3 = load_script("calibrate_stage3")
    p = {"ar1": 0.1, "seeds": [0, 2], "cells": [{"name": "a"}, {"name": "b", "ar1": 0.3}]}
    got = cs3.cells(p)
    assert [(c["name"], c["ar1"]) for c in got] == [("a", 0.1), ("b", 0.3)]
    assert all("cells" not in c for c in got)
    with pytest.raises(ValueError):
        cs3.cells(p | {"cells": [{"name": "a"}, {"name": "a"}]})
    assert [c["name"] for c in cs3.select_cells(p, ["b"])] == ["b"]
    own = cs3.cells(p | {"cells": [{"name": "a"}, {"name": "b", "seeds": [5, 8]}]})
    assert [(w["name"], s) for w, s in cs3.jobs_for(own)] == [
        ("a", 0),
        ("a", 1),
        ("b", 5),
        ("b", 6),
        ("b", 7),
    ]
    with pytest.raises(ValueError):
        cs3.select_cells(p, ["c"])


def test_a_rules_envelope_fdr_is_its_worst_world():
    cs3 = load_script("calibrate_stage3")
    row = dict(seed=0, n_real=1, sharpe=1.0, rule="r", discoveries=1)
    rows = pd.DataFrame(
        [
            row | {"world": "calm", "false": 0, "true": 1},
            row | {"world": "rough", "false": 1, "true": 0},
        ]
    )
    by_rule, _ = cs3.summarise_envelope(rows, target=0.10, margin=0.02)
    assert by_rule.loc["r", "worst_fdr"] == 1.0
    assert by_rule.loc["r", "worst_world"] == "rough"
    assert by_rule.loc["r", "mean_power"] == 0.5
    assert not by_rule.loc["r", "safe"]


def test_the_tail_match_ranks_the_closest_setting_first():
    mt = load_script("match_tails")
    goal = (6.6, 0.24)
    assert mt.distance(6.6, 0.24, goal) == 0.0
    assert mt.distance(7.0, 0.25, goal) < mt.distance(13.2, 0.24, goal)
    assert mt.distance(6.6 * 2, 0.24, goal) == pytest.approx(mt.distance(6.6 / 2, 0.24, goal))


def test_the_tail_match_reads_its_targets_from_the_committed_structures():
    mt = load_script("match_tails")
    p = json.loads((SCRIPTS / "match_tails_stage3.json").read_text(encoding="utf-8"))
    goal = mt.targets(p)
    assert set(goal) == {"crsp-v1", "crsp-v3-50p"}
    assert all(k > 0 and 0 < s < 1 for k, s in goal.values())


def test_fewer_degrees_of_freedom_fatten_the_tails_and_a_larger_garch_alpha_clusters_them():
    mt = load_script("match_tails")
    p = dict(
        seeds=[0, 1],
        search_years=4,
        holdout_years=0.5,
        variants=[4, 4],
        within_corr=0.5,
        across_corr=0.04,
        ar1=0.0,
    )
    garch = (0.05, 0.90)
    normal, student = mt.simulate((p, None, garch)), mt.simulate((p, 4.5, garch))
    assert student["kurt"] > normal["kurt"]
    calm, clustered = mt.simulate((p, 5.0, (0.05, 0.90))), mt.simulate((p, 5.0, (0.22, 0.70)))
    assert clustered["sq_ar1"] > calm["sq_ar1"]


@pytest.mark.parametrize("name", ["calibrate_stage3_envelope", "calibrate_stage3_envelope_confirm"])
def test_the_committed_envelope_files_load(name):
    cs3 = load_script("calibrate_stage3")
    p = json.loads((SCRIPTS / f"{name}.json").read_text(encoding="utf-8"))
    worlds = cs3.cells(p)
    assert len(worlds) == 5
    for world in worlds:
        cs3.load_structure(world)
        cs3.cg._spec(world)
    assert {w["factor_draw"] for w in worlds} == {"block", "normal"}
