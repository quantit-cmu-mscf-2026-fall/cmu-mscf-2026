from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest
from holdout_fakes import approve
from test_factor_evaluation import fake_rows
from test_pipeline_manifest import _register, _registered

from capstone import holdout_authority as authority
from capstone.factors.evaluation import HoldoutError, build_panel, holdout_panel
from capstone.pipeline import holdout_returns, score
from capstone.pipeline.config import Stage3Settings

DATASET = "synthetic:holdout-returns"
SOURCES = {"synthetic_daily": "1" * 64}
ROWS = fake_rows(n_stocks=12, n_days=250)
DATES = pd.DatetimeIndex(sorted(ROWS["date"].unique()))
SEARCH_END, HOLDOUT_START, HOLDOUT_END = DATES[149], DATES[150], DATES[-1]


def rows_through(end):
    return ROWS[ROWS["date"] <= pd.Timestamp(end)]


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTONE_LEDGER_DIR", str(tmp_path / "ledger"))


@pytest.fixture
def search(tmp_path, ledger):
    periods = dict(
        search_end=str(SEARCH_END.date()),
        holdout_start=str(HOLDOUT_START.date()),
        holdout_end=str(HOLDOUT_END.date()),
    )
    panel = build_panel(rows_through(SEARCH_END), "fixture")
    config, found, workdir = _registered(tmp_path, panel, **periods)
    config = replace(
        config,
        thresholds=replace(config.thresholds, q1=0.999, alpha3=0.999, q4=0.999),
        stage3=Stage3Settings("synthetic", seed=2),
    )
    _register(config, found, workdir)
    return config, workdir


def provider(config, workdir):
    return holdout_returns.HoldoutReturns(
        workdir,
        config,
        reader=lambda start, end, access: rows_through(end),
        loader=lambda start, end: rows_through(end),
    )


def prepare(config, workdir, p):
    return score.prepare_holdout(
        workdir,
        config,
        dataset=DATASET,
        source_version="synthetic:v1",
        sources=SOURCES,
        provider=p,
    )


def test_the_rehearsal_reproduces_the_search_matrix(search):
    config, workdir = search
    p = provider(config, workdir)
    protocol = prepare(config, workdir, p)
    assert protocol is not None and p.rehearsed == 0.0


def test_a_provider_that_would_compute_other_returns_is_refused_before_the_look(
    search, monkeypatch
):
    config, workdir = search
    p = provider(config, workdir)
    real = p._variants

    def held_a_day_longer(ids):
        return {
            v: (node, replace(spec, hold=spec.hold + 1)) for v, (node, spec) in real(ids).items()
        }

    monkeypatch.setattr(p, "_variants", held_a_day_longer)
    with pytest.raises(holdout_returns.NotReproduced):
        prepare(config, workdir, p)
    assert not (workdir / score.PROTOCOL_FILE).exists()


def test_the_look_returns_the_survivors_holdout_returns_from_the_search_code(search, tmp_path):
    config, workdir = search
    p = provider(config, workdir)
    protocol = prepare(config, workdir, p)
    approve(protocol, tmp_path)
    score.score(workdir, config, holdout=p, authorizer="owner", synthetic_root=tmp_path)
    saved = pd.read_parquet(workdir / score.HOLDOUT_RETURNS_FILE)
    assert sorted(saved.columns) == protocol.payload["candidate_ids"]
    assert saved.index.min() >= HOLDOUT_START and saved.index.max() <= HOLDOUT_END
    assert saved.notna().any().all()
    reproduction = json.loads((workdir / holdout_returns.REPRODUCTION_FILE).read_text())
    assert reproduction["search_period_max_difference"] <= holdout_returns.TOLERANCE


def test_a_holdout_panel_needs_the_active_looks_access():
    with pytest.raises(authority.HoldoutSealed):
        holdout_panel(ROWS, access=object())
    with pytest.raises(HoldoutError):
        build_panel(ROWS.assign(date=ROWS["date"] + pd.DateOffset(years=10)))
