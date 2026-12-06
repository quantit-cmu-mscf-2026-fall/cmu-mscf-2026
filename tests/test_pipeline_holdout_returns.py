from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pandas as pd
import pytest
from holdout_fakes import approve, make_protocol, open_look
from test_factor_evaluation import fake_rows
from test_pipeline_manifest import _register, _registered

from capstone import gate, runlog
from capstone import holdout_authority as authority
from capstone import shared_data as sd
from capstone.factors import evaluation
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


def provider(config, workdir, reader=None):
    return holdout_returns.HoldoutReturns(
        workdir,
        config,
        reader=reader or (lambda start, end, access: rows_through(end)),
        loader=lambda start, end: rows_through(end),
        source_check=lambda sync=True: ("synthetic:v1", SOURCES),
    )


def gate_looks():
    return [e for e in runlog.read_entries() if e["name"] == gate.LOOK_NAME]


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


def test_a_protocol_whose_sources_the_provider_wont_read_is_refused(search):
    config, workdir = search
    with pytest.raises(authority.HoldoutSealed, match="not what the provider will read"):
        score.prepare_holdout(
            workdir,
            config,
            dataset=DATASET,
            source_version="synthetic:v2",
            sources=SOURCES,
            provider=provider(config, workdir),
        )
    assert not (workdir / score.PROTOCOL_FILE).exists()


def test_data_changed_since_the_protocol_is_refused_before_the_look(search, tmp_path):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)
    changed = provider(config, workdir)
    changed.source_check = lambda sync=True: ("synthetic:v2", SOURCES)
    with pytest.raises(authority.HoldoutSealed, match="frozen sources"):
        score.score(workdir, config, holdout=changed, authorizer="owner", synthetic_root=tmp_path)
    assert gate_looks() == []
    assert authority.status(protocol, synthetic_root=tmp_path)["state"] == "AUTHORIZED"


def test_a_provider_that_no_longer_reproduces_the_search_is_refused_before_the_look(
    search, tmp_path, monkeypatch
):
    config, workdir = search
    p = provider(config, workdir)
    protocol = prepare(config, workdir, p)
    approve(protocol, tmp_path)
    real = p._variants
    monkeypatch.setattr(
        p,
        "_variants",
        lambda ids: {v: (n, replace(sp, hold=sp.hold + 1)) for v, (n, sp) in real(ids).items()},
    )
    with pytest.raises(holdout_returns.NotReproduced):
        score.score(workdir, config, holdout=p, authorizer="owner", synthetic_root=tmp_path)
    assert gate_looks() == []


def test_the_look_records_a_search_period_that_differs(search, tmp_path):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)

    def changed_history(start, end, access):
        rows = rows_through(end).copy()
        early = rows["date"] <= SEARCH_END
        rows.loc[early, "dlyret"] = rows.loc[early, "dlyret"] * 1.5
        return rows

    p = provider(config, workdir, reader=changed_history)
    score.score(workdir, config, holdout=p, authorizer="owner", synthetic_root=tmp_path)
    record = json.loads((workdir / holdout_returns.REPRODUCTION_FILE).read_text())
    assert record["search_period_max_difference"] > holdout_returns.TOLERANCE


def test_a_survivor_that_cannot_be_traded_in_the_look_fails_alone(search, tmp_path, monkeypatch):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)
    real = holdout_returns.factor_outcome

    def broken_in_the_look(node, panel, specs):
        if panel.holdout and not broken_in_the_look.done:
            broken_in_the_look.done = True
            return evaluation.FactorOutcome(error="cannot compute")
        return real(node, panel, specs)

    broken_in_the_look.done = False
    monkeypatch.setattr(holdout_returns, "factor_outcome", broken_in_the_look)
    score.score(
        workdir,
        config,
        holdout=provider(config, workdir),
        authorizer="owner",
        synthetic_root=tmp_path,
    )
    saved = pd.read_parquet(workdir / score.HOLDOUT_RETURNS_FILE)
    empty = [c for c in saved.columns if saved[c].isna().all()]
    record = json.loads((workdir / holdout_returns.REPRODUCTION_FILE).read_text())
    assert len(empty) == 1 and record["errors"] == {empty[0]: "cannot compute"}
    assert len(saved.columns) == len(protocol.payload["candidate_ids"])


def test_a_holdout_panel_is_never_scored_as_a_search(tmp_path):
    protocol = make_protocol()
    approve(protocol, tmp_path)
    with open_look(protocol, tmp_path, candidates=["a" * 16]) as access:
        panel = holdout_panel(ROWS, access=access)
    assert panel.holdout
    with pytest.raises(HoldoutError, match="holdout panel"):
        evaluation.evaluate_factors({}, panel)


def test_rows_past_2020_need_the_real_datasets_look(tmp_path):
    protocol = make_protocol()
    approve(protocol, tmp_path)
    later = ROWS.assign(date=ROWS["date"] + pd.DateOffset(years=7))
    with open_look(protocol, tmp_path, candidates=["a" * 16]) as access:
        with pytest.raises(authority.HoldoutSealed, match="real dataset"):
            holdout_panel(later, access=access)


def test_sources_are_the_shared_files_version_and_the_daily_files_checksum(tmp_path, monkeypatch):
    path = tmp_path / f"{evaluation.DAILY_FILE}.parquet"
    path.write_bytes(b"daily file bytes")
    synced = []
    monkeypatch.setattr(sd, "sync", lambda: synced.append(True))
    monkeypatch.setattr(sd, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(sd, "data_version", lambda: "v-test")
    expected = ("v-test", {evaluation.DAILY_FILE: hashlib.sha256(b"daily file bytes").hexdigest()})
    assert holdout_returns.sources(sync=False) == expected and synced == []
    assert holdout_returns.sources() == expected and synced == [True]


def test_the_default_rehearsal_reads_the_local_file_without_syncing(search, monkeypatch):
    config, workdir = search
    ids = prepare(config, workdir, provider(config, workdir)).payload["candidate_ids"]

    def no_sync(*args, **kwargs):
        raise AssertionError("the rehearsal synced")

    def local(name, *, columns, start, end, auto_sync):
        assert auto_sync is False
        return rows_through(end)

    monkeypatch.setattr(sd, "sync", no_sync)
    monkeypatch.setattr(sd, "load", local)
    gap = holdout_returns.HoldoutReturns(workdir, config).rehearse(ids)
    assert gap <= holdout_returns.TOLERANCE


def test_the_rehearsal_runs_before_the_sources_are_checked(search, tmp_path):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)
    p, calls = provider(config, workdir), []
    rehearse = p.rehearse
    p.rehearse = lambda ids: calls.append("rehearse") or rehearse(ids)
    p.source_check = lambda sync=True: calls.append("check") or ("synthetic:v1", SOURCES)
    score.score(workdir, config, holdout=p, authorizer="owner", synthetic_root=tmp_path)
    assert calls == ["rehearse", "check"]


def test_a_survivor_with_a_regime_operator_is_refused_before_the_look(
    search, tmp_path, monkeypatch
):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)
    monkeypatch.setattr(holdout_returns.tree, "uses_regime", lambda node: True)
    with pytest.raises(holdout_returns.NotReproduced, match="regime"):
        score.score(
            workdir,
            config,
            holdout=provider(config, workdir),
            authorizer="owner",
            synthetic_root=tmp_path,
        )
    assert gate_looks() == []


def test_any_error_for_one_survivor_in_the_look_fails_it_alone(search, tmp_path, monkeypatch):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)
    real = holdout_returns.factor_outcome

    def out_of_memory(node, panel, specs):
        if panel.holdout and not out_of_memory.done:
            out_of_memory.done = True
            raise MemoryError("panel too large")
        return real(node, panel, specs)

    out_of_memory.done = False
    monkeypatch.setattr(holdout_returns, "factor_outcome", out_of_memory)
    score.score(
        workdir,
        config,
        holdout=provider(config, workdir),
        authorizer="owner",
        synthetic_root=tmp_path,
    )
    saved = pd.read_parquet(workdir / score.HOLDOUT_RETURNS_FILE)
    record = json.loads((workdir / holdout_returns.REPRODUCTION_FILE).read_text())
    assert list(record["errors"].values()) == ["MemoryError: panel too large"]
    assert len(saved.columns) == len(protocol.payload["candidate_ids"])


def test_the_returns_are_saved_before_the_reproduction_record(search, tmp_path, monkeypatch):
    config, workdir = search
    protocol = prepare(config, workdir, provider(config, workdir))
    approve(protocol, tmp_path)

    def disk_full(self):
        raise OSError("disk full")

    monkeypatch.setattr(holdout_returns.HoldoutReturns, "write_reproduction", disk_full)
    with pytest.raises(OSError, match="disk full"):
        score.score(
            workdir,
            config,
            holdout=provider(config, workdir),
            authorizer="owner",
            synthetic_root=tmp_path,
        )
    assert (workdir / score.HOLDOUT_RETURNS_FILE).is_file()
