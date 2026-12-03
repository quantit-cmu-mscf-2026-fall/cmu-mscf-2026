"""A finished search's registration and manifest.

`register_search` takes the `e2e.Search` a driver produced and does the one-way part:
it builds the gate config (`e2e.gate_config`), checks the ledger holds a trial for
every variant in the gate's scope, registers the config (`gate.register`, once per
hash), saves the matrix and summary as parquet and writes `<workdir>/manifest.json`.
It refuses a workdir that already holds a manifest.

The manifest records what a later stage needs to re-check: the config digest, the
registered gate config and its hash, the trial count, and the SHA-256 of both
frames. `read_manifest` refuses unknown keys and a gate config that does not match
its hash; `read_frames` refuses a frame whose bytes changed.

Stage 3: when the thresholds set `alpha3`, the digest of the run's factor frame
(`pipeline.stage3.factor_frame` on the gate matrix's dates) is registered and
`stage3` says "measured"; otherwise "unmeasured". The frame is built only when
`alpha3` is set or the run is on real data.

The envelope: a real-data run is registered only under the frozen registration
its config names (`[gate] envelope`, `capstone.envelope`): its thresholds must be
the file's, its gate config takes the file's decision rule and coverage guard, and
its measured structure must lie inside the file's envelope (`OutsideEnvelope`
otherwise). The check and the file's digest are in the manifest (`envelope`).
Synthetic runs are not checked.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

import pandas as pd

from capstone import envelope, gate, intake, runlog
from capstone.pipeline import e2e, stage3
from capstone.pipeline.config import REPO, E2EConfig
from capstone.pipeline.search_identity import config_digest
from capstone.scorecard import TrialScope

__all__ = [
    "MANIFEST_FILE",
    "MATRIX_FILE",
    "SUMMARY_FILE",
    "RunManifest",
    "read_frames",
    "read_manifest",
    "register_search",
    "trials_in_scope",
]

MANIFEST_FILE = "manifest.json"
REFUSAL_FILE = "envelope_refusal.json"
MATRIX_FILE = "search/matrix.parquet"
SUMMARY_FILE = "search/summary.parquet"
STAGE3_UNMEASURED = "unmeasured"
STAGE3_MEASURED = "measured"


@dataclass(frozen=True)
class RunManifest:
    """What a search did and registered."""

    run_id: str
    run_tag: str
    config_digest: str  # `config_digest` of the E2EConfig the search ran with
    data_version: str  # of the search rows
    gate_config: dict  # `GateConfig.to_dict()`, as registered
    gate_config_hash: str
    factors_digest: str | None
    stage3: Literal["measured", "unmeasured"]
    thresholds_source: str  # "config" or "code-defaults" (`E2EConfig.thresholds_source`)
    n_boot: int
    trial_count: int  # ledger trials in the gate's scope after the search
    run_trial_count: int  # this run's own trials (`run_tag` alone)
    model_calls: int
    families: tuple[str, ...]
    n_variants: int
    factor_ids: tuple[str, ...]  # stored from the papers, before deepening
    matrix_file: str  # relative to the workdir
    matrix_digest: str  # SHA-256 of the file's bytes
    summary_file: str
    summary_digest: str
    deepen_rounds: int = 0  # deepen rounds finished
    deepen_stopped: str = ""  # why deepen stopped early ("": it ran every round)
    envelope: dict | None = None  # the envelope check; None for a synthetic run

    def to_dict(self) -> dict:
        out = asdict(self)
        out["families"], out["factor_ids"] = list(self.families), list(self.factor_ids)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> RunManifest:
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown manifest keys: {sorted(unknown)}")
        data = dict(data)
        data["families"], data["factor_ids"] = tuple(data["families"]), tuple(data["factor_ids"])
        return cls(**data)


def read_manifest(path: str | Path) -> RunManifest:
    """The manifest at `path`; refuses unknown keys and an edited gate config."""
    manifest = RunManifest.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    registered = gate.GateConfig.from_dict(manifest.gate_config)
    if registered.config_hash != manifest.gate_config_hash:
        raise ValueError("the manifest's gate config does not match its hash: it was edited")
    return manifest


def trials_in_scope(scope: TrialScope) -> int:
    """The trial count the gate charges for `scope`: `runlog.trial_count` with the
    gate's own entries left out (what `gate.run_gate` computes)."""
    try:
        return runlog.trial_count(
            scope.name,
            include_tags=None if scope.include_tags is None else list(scope.include_tags),
            exclude_tags=[*scope.exclude_tags, gate.GATE_TAG],
        )
    except LookupError:  # the ledger has no trial in scope
        return 0


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_frame(workdir: Path, name: str, digest: str) -> pd.DataFrame:
    path = workdir / name
    if _file_digest(path) != digest:
        raise ValueError(f"{name} changed since the search (its digest differs)")
    return pd.read_parquet(path)


def read_frames(workdir: str | Path, manifest: RunManifest) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The saved (matrix, summary), refused if either file's bytes changed."""
    workdir = Path(workdir)
    return (
        _read_frame(workdir, manifest.matrix_file, manifest.matrix_digest),
        _read_frame(workdir, manifest.summary_file, manifest.summary_digest),
    )


def frozen_envelope_check(
    config: E2EConfig,
    returns: pd.DataFrame,
    family: pd.Series,
    factors: pd.DataFrame,
    *,
    refusal: Path | None = None,
) -> tuple[dict, envelope.FrozenGate] | None:
    """A real-data run's envelope check and its frozen registration (None for a
    synthetic run): `e2e.frozen_registration`'s refusals, then `OutsideEnvelope`
    for a structure outside the envelope, after writing the violations to
    `refusal` when given."""
    frozen = e2e.frozen_registration(config)
    if frozen is None:
        return None
    path = REPO / config.envelope
    structure, violations = envelope.check(returns, family, factors, frozen.envelope)
    if violations:
        if refusal is not None:
            refusal.write_text(
                json.dumps(
                    {"file": config.envelope, "violations": violations, "structure": structure},
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
        raise envelope.OutsideEnvelope(
            f"{config.run_id} is outside the envelope of {config.envelope}: "
            + "; ".join(violations)
        )
    record = {"file": config.envelope, "file_digest": _file_digest(path), "violations": []}
    return record, frozen


def register_search(
    config: E2EConfig,
    found: e2e.Search,
    *,
    data_version: str,
    model_calls: int,
    workdir: str | Path,
    allow_default_thresholds: bool = False,
) -> RunManifest:
    """Register the search's gate config, save its frames and write its manifest.

    The matrix and summary are saved first, so a refused search keeps its scored
    frames; an envelope refusal also leaves `REFUSAL_FILE` with every bound broken.
    Refuses, before registering anything: a workdir that already has a manifest,
    thresholds that are the bare defaults on real data, a real-data run that fails
    `frozen_envelope_check`, `alpha3` without a stage-3 frame, and fewer ledger
    trials in scope than variants (some were not logged)."""
    workdir = Path(workdir)
    path = workdir / MANIFEST_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists: this workdir already holds a registered search")
    funnel_input = intake.from_evaluation(
        found.matrix, found.summary, generator=e2e.generator_name(config), data_version=data_version
    )
    e2e.frozen_registration(config)
    families = tuple(sorted(str(f) for f in funnel_input.family.unique()))
    factors = None
    if config.thresholds.alpha3 is not None or not config.synthetic:
        factors = stage3.factor_frame(config.stage3, funnel_input.returns.index)
    (workdir / MATRIX_FILE).parent.mkdir(parents=True, exist_ok=True)
    found.matrix.to_parquet(workdir / MATRIX_FILE)
    found.summary.to_parquet(workdir / SUMMARY_FILE)
    checked = frozen_envelope_check(
        config,
        funnel_input.returns,
        funnel_input.family,
        factors,
        refusal=workdir / REFUSAL_FILE,
    )
    record, frozen = checked if checked is not None else (None, None)
    digest = None if config.thresholds.alpha3 is None else gate.factors_frame_digest(factors)
    registered = e2e.gate_config(
        config,
        data_version,
        len(families),
        factors_digest=digest,
        frozen=frozen,
        allow_default_thresholds=allow_default_thresholds,
    )
    trials = trials_in_scope(registered.trial_scope)
    if trials < found.matrix.shape[1]:
        raise ValueError(f"{trials} trials in scope for {found.matrix.shape[1]} variants: log them")
    gate.register(registered)
    manifest = RunManifest(
        run_id=config.run_id,
        run_tag=config.run_tag,
        config_digest=config_digest(config),
        data_version=data_version,
        gate_config=registered.to_dict(),
        gate_config_hash=registered.config_hash,
        factors_digest=registered.factors_digest,
        stage3=STAGE3_UNMEASURED if digest is None else STAGE3_MEASURED,
        thresholds_source=config.thresholds_source,
        n_boot=registered.n_boot,
        trial_count=trials,
        run_trial_count=trials_in_scope(TrialScope(include_tags=(config.run_tag,))),
        model_calls=model_calls,
        families=families,
        n_variants=int(found.matrix.shape[1]),
        factor_ids=found.factor_ids,
        matrix_file=MATRIX_FILE,
        matrix_digest=_file_digest(workdir / MATRIX_FILE),
        summary_file=SUMMARY_FILE,
        summary_digest=_file_digest(workdir / SUMMARY_FILE),
        deepen_rounds=found.deepen_rounds,
        deepen_stopped=found.deepen_stopped,
        envelope=record,
    )
    path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return manifest
