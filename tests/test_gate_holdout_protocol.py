from __future__ import annotations

import pandas as pd
import pytest
from gate_helpers import AUTHORIZER, Holdout, config_for, log_trials, market, search_of
from holdout_fakes import approve

from capstone import gate, runlog
from capstone import holdout_authority as authority
from capstone.artifacts import digest

DATASET = "synthetic:gate-market"


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTONE_LEDGER_DIR", str(tmp_path / "ledger"))


@pytest.fixture(scope="module")
def m():
    raw = market(seed=1, share_real=0.3)
    names = {c: f"{i:016x}-{i:08x}" for i, c in enumerate(raw.returns.columns)}
    return raw.__class__(
        returns=raw.returns.rename(columns=names),
        family=raw.family.rename(index=names),
        truth=raw.truth,
        search_end=raw.search_end,
        holdout_start=raw.holdout_start,
        holdout_end=raw.holdout_end,
    )


def registered(m, **overrides):
    log_trials(m.returns.shape[1])
    config = config_for(m, **overrides)
    gate.register(config)
    return config


def protocol_for(config, candidates, *, period=None):
    procedure = digest("gate stage 4")
    evidence = {
        "qualified": True,
        "generator_id": config.generator,
        "procedure_id": procedure,
        "config_hash": config.config_hash,
    }
    return authority.prepare_protocol(
        config,
        dataset=DATASET,
        period=period or (config.holdout_start, config.holdout_end),
        source_version="synthetic:v1",
        sources={"synthetic_daily": "1" * 64},
        procedure_id=procedure,
        candidate_ids=list(candidates),
        calibration={
            "evidence_id": digest(evidence),
            "evidence": evidence,
            "generator_id": config.generator,
            "procedure_id": procedure,
            "config_hash": config.config_hash,
        },
    )


class AuthorizedHoldout(Holdout):
    def __call__(self, ids, start, end, access):
        authority.validate_access(access, dataset=DATASET)
        self.access = access
        return super().__call__(ids, start, end)


def gate_run(config, m, root, protocol, holdout=None):
    return gate.run_gate(
        config,
        search_of(m),
        m.family,
        holdout=holdout or AuthorizedHoldout(m.returns, config.config_hash),
        authorizer=AUTHORIZER,
        protocol=protocol,
        synthetic_root=root,
    )


def gate_looks(config):
    return [
        e
        for e in runlog.read_entries()
        if e["name"] == gate.LOOK_NAME and e["params"]["config_hash"] == config.config_hash
    ]


def test_the_survivors_are_computed_without_opening_or_logging_anything(ledger, m):
    config = registered(m)
    before = runlog.read_entries()
    survivors = gate.stage3_survivors(config, search_of(m), m.family)
    assert survivors and list(survivors) == sorted(survivors)
    assert runlog.read_entries() == before


def test_an_authorized_protocol_opens_the_holdout_once_for_exactly_the_survivors(
    ledger, m, tmp_path
):
    config = registered(m)
    survivors = gate.stage3_survivors(config, search_of(m), m.family)
    protocol = protocol_for(config, survivors)
    approve(protocol, tmp_path)
    holdout = AuthorizedHoldout(m.returns, config.config_hash)
    gate_run(config, m, tmp_path, protocol, holdout)
    ((ids, start, end, looks_logged_before_call),) = holdout.calls
    assert sorted(ids) == list(survivors) and looks_logged_before_call == 1
    assert authority.status(protocol, synthetic_root=tmp_path)["state"] == "SPENT"
    (look,) = gate_looks(config)
    assert look["params"]["holdout_protocol"] == protocol.id
    assert [e["name"] for e in runlog.read_entries()].count(authority.LOOK_RUN_NAME) == 1


@pytest.mark.parametrize(
    "wrong",
    ["unauthorized", "other candidates", "other period"],
)
def test_a_protocol_that_does_not_authorize_this_look_is_refused_before_it(
    ledger, m, tmp_path, wrong
):
    config = registered(m)
    survivors = gate.stage3_survivors(config, search_of(m), m.family)
    if wrong == "other candidates":
        protocol = protocol_for(config, [*survivors[1:], "f" * 16])
    elif wrong == "other period":
        protocol = protocol_for(config, survivors, period=(config.holdout_start, "1998-12-31"))
    else:
        protocol = protocol_for(config, survivors)
    if wrong != "unauthorized":
        approve(protocol, tmp_path)
    holdout = AuthorizedHoldout(m.returns, config.config_hash)
    with pytest.raises(authority.HoldoutSealed):
        gate_run(config, m, tmp_path, protocol, holdout)
    assert holdout.calls == [] and gate_looks(config) == []
    assert authority.status(protocol, synthetic_root=tmp_path)["state"] != "SPENT"


def test_a_new_registration_cannot_renew_a_spent_look(ledger, m, tmp_path):
    config = registered(m)
    survivors = gate.stage3_survivors(config, search_of(m), m.family)
    first = protocol_for(config, survivors)
    approve(first, tmp_path)
    gate_run(config, m, tmp_path, first)
    again = registered(m, seed=1)
    second = protocol_for(again, gate.stage3_survivors(again, search_of(m), m.family))
    with pytest.raises(authority.HoldoutSealed, match="different frozen final protocol"):
        approve(second, tmp_path)


REAL = dict(data_version="crsp-fixture", holdout_start="2021-01-01", holdout_end="2025-12-31")


def test_real_data_needs_a_protocol_before_the_look(ledger, m):
    config = registered(m, **REAL)
    holdout = Holdout(m.returns, config.config_hash)
    with pytest.raises(authority.HoldoutSealed, match="authorized protocol"):
        gate.run_gate(config, search_of(m), m.family, holdout=holdout, authorizer=AUTHORIZER)
    assert holdout.calls == [] and gate_looks(config) == []


def test_real_data_needs_the_real_datasets_protocol(ledger, m, tmp_path):
    config = registered(m, **REAL)
    protocol = protocol_for(config, gate.stage3_survivors(config, search_of(m), m.family))
    approve(protocol, tmp_path)
    with pytest.raises(authority.HoldoutSealed, match="real dataset"):
        gate_run(config, m, tmp_path, protocol)
    assert gate_looks(config) == []


def test_a_gate_whose_holdout_ends_before_the_real_one_needs_no_protocol(ledger, m):
    config = registered(m, data_version="crsp-fixture")
    holdout = Holdout(m.returns, config.config_hash)
    gate.run_gate(config, search_of(m), m.family, holdout=holdout, authorizer=AUTHORIZER)
    assert len(holdout.calls) == 1


def test_a_synthetic_gate_without_a_protocol_is_unchanged(ledger, m):
    config = registered(m)
    holdout = Holdout(m.returns, config.config_hash)
    gate.run_gate(config, search_of(m), m.family, holdout=holdout, authorizer=AUTHORIZER)
    assert len(holdout.calls) == 1 and gate_looks(config)[0]["params"]["holdout_protocol"] is None
    assert isinstance(holdout.calls[0][1], pd.Timestamp)


@pytest.fixture
def real_store(tmp_path, monkeypatch):
    """The real dataset's authority store, in a temporary HOME."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def real_protocol(config, candidates):
    protocol = protocol_for(config, candidates)
    row = protocol.payload | {"dataset": authority.REAL_DATASET}
    return authority.FinalHoldoutProtocol(authority.canonical(row))


def test_a_synthetic_config_cannot_spend_the_real_look(ledger, m, real_store):
    config = registered(m, **{k: v for k, v in REAL.items() if k != "data_version"})
    survivors = gate.stage3_survivors(config, search_of(m), m.family)
    protocol = real_protocol(config, survivors)
    approve(protocol, None)
    with pytest.raises(authority.HoldoutSealed, match="does not match this config"):
        gate_run(config, m, None, protocol)
    assert gate_looks(config) == [] and not authority.real_look_spent()


def test_a_provider_that_cannot_take_the_access_is_refused_before_the_look(ledger, m, tmp_path):
    config = registered(m)
    protocol = protocol_for(config, gate.stage3_survivors(config, search_of(m), m.family))
    approve(protocol, tmp_path)
    three_arguments = Holdout(m.returns, config.config_hash)
    with pytest.raises(TypeError, match="must take 4 arguments"):
        gate_run(config, m, tmp_path, protocol, three_arguments)
    assert gate_looks(config) == []
    assert authority.status(protocol, synthetic_root=tmp_path)["state"] == "AUTHORIZED"


def test_a_real_look_already_on_the_ledger_is_refused_before_the_gates_look(ledger, m, real_store):
    config = registered(m, **REAL)
    protocol = real_protocol(config, gate.stage3_survivors(config, search_of(m), m.family))
    approve(protocol, None)
    runlog.log_run(authority.LOOK_RUN_NAME, params={"dataset": authority.REAL_DATASET})
    with pytest.raises(authority.HoldoutSpent):
        gate_run(config, m, None, protocol)
    assert gate_looks(config) == []
