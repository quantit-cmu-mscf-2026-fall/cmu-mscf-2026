from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from holdout_fakes import approve
from test_factor_evaluation import fake_rows
from test_pipeline_manifest import REAL, _register, _registered

from capstone import envelope, gate, runlog
from capstone import holdout_authority as authority
from capstone.factors.evaluation import build_panel
from capstone.pipeline import e2e, holdout_returns, score, stage3
from capstone.pipeline.config import REPO, Stage3Settings

DATASET = "synthetic:e2e-market"
SOURCES = {"synthetic_daily": "1" * 64}


@pytest.fixture(scope="module")
def panel():
    return build_panel(fake_rows(n_stocks=12, n_days=150), "fixture")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTONE_LEDGER_DIR", str(tmp_path / "ledger"))


class Provider:
    def __init__(self):
        self.calls = []

    def __call__(self, ids, start, end, access):
        authority.validate_access(access, dataset=DATASET)
        self.calls.append(tuple(ids))
        dates = pd.bdate_range(start, end)
        rng = np.random.default_rng(0)
        return pd.DataFrame(rng.normal(0, 0.01, (len(dates), len(ids))), dates, list(ids))


@pytest.fixture
def search(tmp_path, panel, ledger):
    loose = dict(q1=0.999, alpha3=0.999, q4=0.999)
    periods = dict(search_end=str(panel.universe.index.max().date()), holdout_start="2016-01-04")
    config, found, workdir = _registered(tmp_path, panel, holdout_end="2016-12-30", **periods)
    config = replace(
        config,
        thresholds=replace(config.thresholds, **loose),
        stage3=Stage3Settings("synthetic", seed=2),
    )
    _register(config, found, workdir)
    return config, workdir


def prepare(config, workdir):
    return score.prepare_holdout(
        workdir, config, dataset=DATASET, source_version="synthetic:v1", sources=SOURCES
    )


def gate_looks():
    return [e for e in runlog.read_entries() if e["name"] == gate.LOOK_NAME]


def test_the_protocol_names_the_survivors_and_preparing_it_logs_nothing(search):
    config, workdir = search
    before = runlog.read_entries()
    protocol = prepare(config, workdir)
    inputs = score.gate_inputs(workdir, config)
    survivors = gate.stage3_survivors(
        inputs.registered, inputs.returns, inputs.family, factors=inputs.factors
    )
    assert survivors and protocol.payload["candidate_ids"] == list(survivors)
    assert protocol.payload["config_hash"] == inputs.registered.config_hash
    assert protocol.payload["period"] == [
        inputs.registered.holdout_start,
        inputs.registered.holdout_end,
    ]
    saved = json.loads((workdir / score.PROTOCOL_FILE).read_text(encoding="utf-8"))
    assert saved["protocol_id"] == protocol.id and saved["authorized"] is False
    assert runlog.read_entries() == before


def test_scoring_before_a_person_authorizes_opens_nothing(search, tmp_path):
    config, workdir = search
    prepare(config, workdir)
    provider = Provider()
    with pytest.raises(authority.HoldoutSealed):
        score.score(workdir, config, holdout=provider, authorizer="owner", synthetic_root=tmp_path)
    assert provider.calls == [] and gate_looks() == []
    assert not list(workdir.glob("reports/*"))


def test_an_authorized_score_spends_the_one_look_and_writes_the_report(search, tmp_path):
    config, workdir = search
    protocol = prepare(config, workdir)
    approve(protocol, tmp_path)
    provider = Provider()
    result = score.score(
        workdir, config, holdout=provider, authorizer="owner", synthetic_root=tmp_path
    )
    assert [sorted(c) for c in provider.calls] == [protocol.payload["candidate_ids"]]
    (look,) = gate_looks()
    assert look["params"]["holdout_protocol"] == protocol.id
    assert authority.status(protocol, synthetic_root=tmp_path)["state"] == "SPENT"
    registered = score.gate_inputs(workdir, config).registered
    assert e2e.report_path(workdir, registered).exists()
    saved = pd.read_parquet(workdir / score.HOLDOUT_RETURNS_FILE)
    assert sorted(saved.columns) == protocol.payload["candidate_ids"]
    assert result.header.config_hash == registered.config_hash
    with pytest.raises(gate.HoldoutAlreadyOpened):
        score.score(workdir, config, holdout=provider, authorizer="owner", synthetic_root=tmp_path)


def test_another_config_or_an_edited_protocol_is_refused(search, tmp_path):
    config, workdir = search
    with pytest.raises(ValueError, match="not the one the search ran with"):
        score.gate_inputs(workdir, replace(config, seed=config.seed + 1))
    prepare(config, workdir)
    path = workdir / score.PROTOCOL_FILE
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["protocol"]["candidate_ids"] = saved["protocol"]["candidate_ids"][:1]
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(authority.HoldoutSealed, match="was edited"):
        score.score(
            workdir, config, holdout=Provider(), authorizer="owner", synthetic_root=tmp_path
        )
    assert gate_looks() == []


def test_scoring_survivors_without_a_prepared_protocol_opens_nothing(search, tmp_path):
    config, workdir = search
    provider = Provider()
    with pytest.raises(authority.HoldoutSealed, match="prepare_holdout"):
        score.score(workdir, config, holdout=provider, authorizer="owner", synthetic_root=tmp_path)
    assert provider.calls == [] and gate_looks() == []


def test_a_synthetic_search_cannot_prepare_the_real_datasets_protocol(search):
    config, workdir = search
    with pytest.raises(authority.HoldoutSealed, match="does not match"):
        score.prepare_holdout(
            workdir,
            config,
            dataset=authority.REAL_DATASET,
            source_version="synthetic:v1",
            sources=SOURCES,
        )
    assert not (workdir / score.PROTOCOL_FILE).exists()


def test_holdout_returns_are_kept_when_the_gate_then_fails(search, tmp_path):
    config, workdir = search
    protocol = prepare(config, workdir)
    approve(protocol, tmp_path)

    def one_column_too_many(ids, start, end, access):
        frame = Provider()(ids, start, end, access)
        return frame.assign(extra=0.0)

    with pytest.raises(ValueError, match="the look is spent"):
        score.score(
            workdir,
            config,
            holdout=one_column_too_many,
            authorizer="owner",
            synthetic_root=tmp_path,
        )
    assert "extra" in pd.read_parquet(workdir / score.HOLDOUT_RETURNS_FILE).columns


def test_a_real_look_needs_a_run_registered_under_a_frozen_registration(search, monkeypatch):
    config, workdir = search
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    with pytest.raises(authority.HoldoutSealed, match="frozen registration"):
        score.prepare_holdout(
            workdir,
            config,
            dataset=authority.REAL_DATASET,
            source_version="v1",
            sources=SOURCES,
        )
    assert not (workdir / score.PROTOCOL_FILE).exists()


def test_a_frozen_file_changed_after_registration_is_refused(tmp_path, panel, ledger, monkeypatch):
    history = stage3.factor_frame(Stage3Settings("synthetic"), pd.bdate_range("1980", "2030"))
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    monkeypatch.setattr(envelope, "check", lambda *args: ({}, []))
    frozen_file = tmp_path / "frozen.json"
    frozen_file.write_bytes((REPO / "scripts" / "gate_frozen.json").read_bytes())
    config, found, workdir = _registered(tmp_path, panel, **REAL | {"envelope": str(frozen_file)})
    _register(config, found, workdir)
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    changed = json.loads(frozen_file.read_text(encoding="utf-8")) | {"min_holdout_coverage": 0.8}
    frozen_file.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(authority.HoldoutSealed, match="changed since"):
        score.score(workdir, config, holdout=Provider(), authorizer="owner")
    assert gate_looks() == []


def test_a_real_look_needs_a_rehearsed_provider(tmp_path, panel, ledger, monkeypatch):
    history = stage3.factor_frame(Stage3Settings("synthetic"), pd.bdate_range("1980", "2030"))
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    monkeypatch.setattr(envelope, "check", lambda *args: ({}, []))
    config, found, workdir = _registered(tmp_path, panel, **REAL)
    _register(config, found, workdir)
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    with pytest.raises(authority.HoldoutSealed, match="rehearsed first"):
        score.prepare_holdout(
            workdir, config, dataset=authority.REAL_DATASET, source_version="v1", sources=SOURCES
        )
    assert not (workdir / score.PROTOCOL_FILE).exists()


def test_a_real_looks_provider_must_be_this_runs_holdout_returns(
    tmp_path, panel, ledger, monkeypatch
):
    history = stage3.factor_frame(Stage3Settings("synthetic"), pd.bdate_range("1980", "2030"))
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    monkeypatch.setattr(envelope, "check", lambda *args: ({}, []))
    config, found, workdir = _registered(tmp_path, panel, **REAL)
    _register(config, found, workdir)
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    with pytest.raises(authority.HoldoutSealed, match="this run's HoldoutReturns"):
        score.score(workdir, config, holdout=Provider(), authorizer="owner")
    assert gate_looks() == []


def test_the_committed_frozen_file_has_the_pinned_digest():
    data = (REPO / "scripts" / "gate_frozen.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == envelope.FROZEN_SHA256


def test_a_real_look_under_a_frozen_file_other_than_the_committed_one_is_refused(
    tmp_path, panel, ledger, monkeypatch
):
    history = stage3.factor_frame(Stage3Settings("synthetic"), pd.bdate_range("1980", "2030"))
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    monkeypatch.setattr(envelope, "check", lambda *args: ({}, []))
    own = json.loads((REPO / "scripts" / "gate_frozen.json").read_text(encoding="utf-8"))
    own["envelope"]["max_ar1_median"] = 0.99
    frozen_file = tmp_path / "frozen.json"
    frozen_file.write_text(json.dumps(own), encoding="utf-8")
    config, found, workdir = _registered(tmp_path, panel, **REAL | {"envelope": str(frozen_file)})
    _register(config, found, workdir)
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    with pytest.raises(authority.HoldoutSealed, match="not the committed frozen registration"):
        prepare(config, workdir)
    with pytest.raises(authority.HoldoutSealed, match="not the committed frozen registration"):
        score.score(workdir, config, holdout=Provider(), authorizer="owner")
    assert gate_looks() == []


def test_holdout_returns_that_are_not_a_frame_are_still_saved(tmp_path):
    path = tmp_path / score.HOLDOUT_RETURNS_FILE
    provider = score._saving(lambda *args: {"a": pd.Series([0.01, -0.02])}, path)
    returned = provider(["a"], "2021-01-04", "2021-01-05", None)
    assert isinstance(returned, pd.DataFrame)
    assert list(pd.read_parquet(path).columns) == ["a"]


@pytest.mark.parametrize(
    "part",
    [
        {"reader": lambda start, end, access: None},
        {"loader": lambda start, end: None},
        {"source_check": lambda sync=True: ("v1", SOURCES)},
        {"workdir": "elsewhere"},
    ],
)
def test_a_real_looks_provider_must_use_its_own_parts(tmp_path, panel, ledger, monkeypatch, part):
    history = stage3.factor_frame(Stage3Settings("synthetic"), pd.bdate_range("1980", "2030"))
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    monkeypatch.setattr(envelope, "check", lambda *args: ({}, []))
    config, found, workdir = _registered(tmp_path, panel, **REAL)
    _register(config, found, workdir)
    monkeypatch.setattr(score.gate, "reaches_real_holdout", lambda registered: True)
    parts = {"workdir": workdir, "config": config} | part
    holdout = holdout_returns.HoldoutReturns(**parts)
    with pytest.raises(authority.HoldoutSealed, match="this run's HoldoutReturns"):
        score.score(workdir, config, holdout=holdout, authorizer="owner")
    assert gate_looks() == []
