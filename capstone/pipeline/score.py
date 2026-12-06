"""Score a registered search: stages 1-3, a holdout protocol a person authorizes, one look.

`prepare_holdout` saves the protocol naming the stage-3 survivors; after a person
authorizes it (`holdout_authority.authorize`), `score` runs the gate under it. The
`holdout` provider is called once, after the look is spent, with the survivors' ids,
the holdout start and end, and the look's access; it is not called when nothing
survives stage 3.

A protocol binds the `capstone` package's code and the runtime's library versions
(`holdout_authority.code_identity`, `runtime_identity`): after either changes it
cannot be scored, and a new protocol for the same dataset cannot be authorized. Prepare
it on the code that will score, and change neither until `score` has run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from capstone import envelope, gate, holdout_authority, intake
from capstone.artifacts import canonical, digest
from capstone.funnel import thresholds_dict
from capstone.pipeline import e2e, holdout_returns, manifest, stage3
from capstone.pipeline.config import REPO, E2EConfig
from capstone.pipeline.holdout_returns import HoldoutReturns
from capstone.pipeline.search_identity import config_digest
from capstone.scorecard import GateResult, write_report

__all__ = [
    "HOLDOUT_RETURNS_FILE",
    "PROTOCOL_FILE",
    "GateInputs",
    "gate_inputs",
    "prepare_holdout",
    "score",
]

PROTOCOL_FILE = "holdout_protocol.json"
HOLDOUT_RETURNS_FILE = "holdout_returns.parquet"


@dataclass(frozen=True)
class GateInputs:
    registered: gate.GateConfig
    record: manifest.RunManifest
    returns: pd.DataFrame
    family: pd.Series
    factors: pd.DataFrame | None


def gate_inputs(workdir: str | Path, config: E2EConfig) -> GateInputs:
    """What `run_gate` needs for the search registered in `workdir`. Refuses a config
    other than the one the search ran with, a saved frame whose bytes changed, and a
    factor frame whose digest is not the registered one."""
    workdir = Path(workdir)
    record = manifest.read_manifest(workdir / manifest.MANIFEST_FILE)
    if config_digest(config) != record.config_digest:
        raise ValueError(f"{config.run_id}: this config is not the one the search ran with")
    matrix, summary = manifest.read_frames(workdir, record)
    gate_input = intake.from_evaluation(
        matrix, summary, generator=e2e.generator_name(config), data_version=record.data_version
    )
    registered = gate.GateConfig.from_dict(record.gate_config)
    factors = None
    if registered.factors_digest is not None:
        factors = stage3.factor_frame(config.stage3, gate_input.returns.index)
        if gate.factors_frame_digest(factors) != registered.factors_digest:
            raise ValueError("the factor frame is not the one the search registered")
    return GateInputs(registered, record, gate_input.returns, gate_input.family, factors)


def _check_frozen(inputs: GateInputs, config: E2EConfig) -> None:
    """For a real look: the registration must be the frozen one, unchanged since."""
    registered = inputs.registered
    if not gate.reaches_real_holdout(registered):
        return
    frozen = e2e.frozen_registration(config)
    record = inputs.record.envelope
    if frozen is None or record is None:
        raise holdout_authority.HoldoutSealed(
            f"{config.run_id}: a real look needs a run registered under a frozen registration"
        )
    if record["file_digest"] != envelope.FROZEN_SHA256:
        raise holdout_authority.HoldoutSealed(
            f"{config.run_id}: {record['file']} is not the committed frozen registration"
        )
    if record["file_digest"] != hashlib.sha256((REPO / record["file"]).read_bytes()).hexdigest():
        raise holdout_authority.HoldoutSealed(
            f"{record['file']} changed since {config.run_id} was registered against it"
        )
    registered_as = (
        thresholds_dict(registered.thresholds),
        registered.decision_rule,
        registered.min_holdout_coverage,
    )
    if (
        registered_as
        != (
            thresholds_dict(frozen.thresholds),
            frozen.decision_rule,
            frozen.min_holdout_coverage,
        )
        or registered.n_boot < frozen.min_n_boot
    ):
        raise holdout_authority.HoldoutSealed(
            f"{config.run_id}: the registered gate config is not the frozen set in {record['file']}"
        )


def _check_provider(holdout, protocol, workdir: Path, config: E2EConfig, real: bool) -> None:
    """Before the look: a real look's provider is this run's `HoldoutReturns`, and a
    `HoldoutReturns` under a protocol reads the frozen sources and still reproduces
    the search matrix for the protocol's candidates."""
    is_ours = (
        isinstance(holdout, HoldoutReturns)
        and holdout.workdir.resolve() == workdir.resolve()
        and config_digest(holdout.config) == config_digest(config)
        and holdout.reader is holdout_returns._shared_reader
        and holdout.loader is None
        and holdout.source_check is holdout_returns.sources
    )
    if real and not is_ours:
        raise holdout_authority.HoldoutSealed(
            "a real look's provider must be this run's HoldoutReturns (pipeline.holdout_returns)"
        )
    if protocol is None or not isinstance(holdout, HoldoutReturns):
        return
    row = protocol.payload
    holdout.rehearse(row["candidate_ids"])
    if (row["source_version"], row["sources"]) != holdout.source_check(sync=False):
        raise holdout_authority.HoldoutSealed(
            "the data the provider would read is not the protocol's frozen sources"
        )


def _saving(holdout, path: Path):
    """`holdout`, with what it returns saved to `path` before the gate checks it."""

    def provider(ids, start, end, access):
        frame = pd.DataFrame(holdout(ids, start, end, access))
        frame.to_parquet(path)
        if isinstance(holdout, HoldoutReturns):
            holdout.write_reproduction()
        return frame

    return provider


def _procedure_id(registered: gate.GateConfig) -> str:
    return digest({"procedure": "capstone.pipeline.score", "config_hash": registered.config_hash})


def prepare_holdout(
    workdir: str | Path,
    config: E2EConfig,
    *,
    dataset: str,
    source_version: str,
    sources: dict[str, str],
    provider=None,
) -> holdout_authority.FinalHoldoutProtocol | None:
    """The frozen protocol for this search's one look, saved for review (None: no
    survivor). `dataset` must be `holdout_authority.REAL_DATASET` exactly when the
    registered holdout is the real one (`gate.reaches_real_holdout`); `sources` maps
    each file the holdout read will use to its SHA-256. The manifest's envelope check
    is cited as the calibration evidence. `provider` (a `holdout_returns.HoldoutReturns`)
    is rehearsed on the search period first: it must reproduce the saved search matrix
    for the survivors, and `source_version` and `sources` must be what it will read
    (`provider.source_check()`). For a real look, refuses a run not registered under its config's
    frozen registration, one whose frozen file has changed, and no provider."""
    inputs = gate_inputs(workdir, config)
    _check_frozen(inputs, config)
    registered = inputs.registered
    if provider is None and gate.reaches_real_holdout(registered):
        raise holdout_authority.HoldoutSealed(
            f"{config.run_id}: a real look needs its holdout provider rehearsed first"
        )
    survivors = gate.stage3_survivors(
        inputs.registered, inputs.returns, inputs.family, factors=inputs.factors
    )
    if not survivors:
        return None
    if provider is not None:
        if (source_version, sources) != provider.source_check():
            raise holdout_authority.HoldoutSealed(
                "the protocol's source version and sources are not what the provider will read"
            )
        provider.rehearse(list(survivors))
    if (dataset == holdout_authority.REAL_DATASET) != gate.reaches_real_holdout(registered):
        raise holdout_authority.HoldoutSealed(
            f"{config.run_id}: dataset {dataset!r} does not match the registered holdout"
        )
    procedure = _procedure_id(registered)
    evidence = {
        "qualified": True,
        "generator_id": registered.generator,
        "procedure_id": procedure,
        "config_hash": registered.config_hash,
        "envelope_check": inputs.record.envelope,
    }
    protocol = holdout_authority.prepare_protocol(
        registered,
        dataset=dataset,
        period=(registered.holdout_start, registered.holdout_end),
        source_version=source_version,
        sources=sources,
        procedure_id=procedure,
        candidate_ids=list(survivors),
        calibration={
            "evidence_id": digest(evidence),
            "evidence": evidence,
            "generator_id": registered.generator,
            "procedure_id": procedure,
            "config_hash": registered.config_hash,
        },
    )
    holdout_authority.save_protocol(protocol, Path(workdir) / PROTOCOL_FILE)
    return protocol


def _saved_protocol(workdir: Path) -> holdout_authority.FinalHoldoutProtocol | None:
    path = workdir / PROTOCOL_FILE
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    protocol = holdout_authority.FinalHoldoutProtocol(canonical(saved["protocol"]))
    if protocol.id != saved["protocol_id"]:
        raise holdout_authority.HoldoutSealed(f"{path} was edited: its id does not match")
    return protocol


def score(
    workdir: str | Path,
    config: E2EConfig,
    *,
    holdout,
    authorizer: str,
    synthetic_root: str | Path | None = None,
) -> GateResult:
    """Run the registered gate once under the saved protocol and write its report;
    returns the result. The holdout returns are saved to `HOLDOUT_RETURNS_FILE` as
    soon as the provider gives them. Refuses, before anything is opened, survivors
    without a saved protocol (`prepare_holdout` first), an edited protocol file, what
    `prepare_holdout` refuses for a real look, a real look's provider that is not this
    run's `HoldoutReturns`, and a `HoldoutReturns` whose data is not the protocol's
    frozen sources or that no longer reproduces the search matrix."""
    workdir = Path(workdir)
    inputs = gate_inputs(workdir, config)
    _check_frozen(inputs, config)
    protocol = _saved_protocol(workdir)
    _check_provider(
        holdout, protocol, workdir, config, gate.reaches_real_holdout(inputs.registered)
    )
    if protocol is None and gate.stage3_survivors(
        inputs.registered, inputs.returns, inputs.family, factors=inputs.factors
    ):
        raise holdout_authority.HoldoutSealed(
            f"no {PROTOCOL_FILE} in {workdir}: prepare_holdout, and have it authorized, first"
        )
    result = gate.run_gate(
        inputs.registered,
        inputs.returns,
        inputs.family,
        holdout=holdout if protocol is None else _saving(holdout, workdir / HOLDOUT_RETURNS_FILE),
        authorizer=authorizer,
        factors=inputs.factors,
        protocol=protocol,
        synthetic_root=synthetic_root,
    )
    write_report(result, e2e.report_path(workdir, inputs.registered))
    return result
