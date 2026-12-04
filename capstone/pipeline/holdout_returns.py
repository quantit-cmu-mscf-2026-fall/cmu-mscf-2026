"""The stage-3 survivors' holdout returns, computed as the search computed theirs.

`HoldoutReturns` is the holdout provider `pipeline.score` hands the gate. Called
once inside the look (`holdout_authority.open_once`), it reads the shared daily
file from the search's start to the holdout's end under the look's access, builds
one panel over the whole span (`evaluation.holdout_panel`), and trades each
survivor's stored factor by its variant's spec through `evaluation.factor_outcome`.
A survivor that cannot be traded there gets an all-NaN column, so it fails stage 4
untested, and its error is recorded. Nothing is logged as a trial.

Before the look, `rehearse` runs the same path on the search period alone and
refuses unless it reproduces the saved search matrix for those variants. Inside
the look, the search-period part of the panel is compared again; the largest
difference and any errors are saved next to the returns (`REPRODUCTION_FILE`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from capstone import shared_data as sd
from capstone.factors import store, tree
from capstone.factors.evaluation import (
    COLUMNS,
    DAILY_FILE,
    TradingSpec,
    build_panel,
    factor_outcome,
    holdout_panel,
)
from capstone.pipeline import manifest
from capstone.pipeline.config import E2EConfig
from capstone.pipeline.rows import sorted_rows
from capstone.pipeline.search_cache import CachedRows

__all__ = ["REPRODUCTION_FILE", "TOLERANCE", "HoldoutReturns", "NotReproduced", "sources"]

REPRODUCTION_FILE = "holdout_reproduction.json"
TOLERANCE = 1e-12


class NotReproduced(ValueError):
    """The provider's search-period returns differ from the saved search matrix."""


def sources(sync: bool = True) -> tuple[str, dict[str, str]]:
    """(source version, {daily file: SHA-256}) for a real protocol's `source_version`
    and `sources`: what `sd.load` checks under the look's access. `sync=False` hashes
    the local file as it is, which is what the look will read."""
    if sync:
        sd.sync()
    with (sd.cache_dir() / f"{DAILY_FILE}.parquet").open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    return sd.data_version(), {DAILY_FILE: checksum}


def _shared_reader(start, end, access) -> pd.DataFrame:
    return sd.load(
        DAILY_FILE,
        columns=COLUMNS,
        start=start,
        end=end,
        auto_sync=False,
        holdout_access=access,
    )


@dataclass
class HoldoutReturns:
    """The provider for the search registered in `workdir`, run with `config`.
    `reader(start, end, access)` and `loader(start, end)` default to the shared
    daily file (under the look's access) and the search's own cached rows."""

    workdir: Path
    config: E2EConfig
    reader: Callable = _shared_reader
    loader: Callable | None = None
    source_check: Callable = sources
    rehearsed: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir)

    def _variants(self, ids: Sequence[str]) -> dict[str, tuple[tree.Node, TradingSpec]]:
        con = store.connect(self.workdir / store.DB_FILENAME, readonly=True)
        try:
            expressions = {f["id"]: f["expression"] for f in store.factors(con)}
            stored = {v["id"]: v for v in store.variants(con)}
        finally:
            con.close()
        missing = [i for i in ids if i not in stored]
        if missing:
            raise KeyError(f"variants not in {store.DB_FILENAME}: {missing}")
        out = {}
        for vid in ids:
            spec = stored[vid]["spec"]
            node = tree.parse(
                expressions[stored[vid]["factor_id"]],
                regime_operators=self.config.regime_operators,
            )
            out[vid] = (node, TradingSpec(spec["hold"], spec["neutral"]))
        return out

    def _returns(self, panel, ids: Sequence[str]) -> tuple[pd.DataFrame, dict[str, str]]:
        """Each variant's net returns on `panel` (all-NaN where it cannot be traded),
        and the errors."""
        columns, errors = {}, {}
        for vid, (node, spec) in self._variants(ids).items():
            outcome = factor_outcome(node, panel, [spec])
            problem = outcome.error or outcome.refused
            if problem is not None:
                errors[vid] = problem
                columns[vid] = pd.Series(np.nan, index=panel.universe.index)
            else:
                columns[vid] = outcome.results[0][1]
        return pd.DataFrame(columns), errors

    def _difference(self, returns: pd.DataFrame, ids: Sequence[str]) -> float:
        record = manifest.read_manifest(self.workdir / manifest.MANIFEST_FILE)
        matrix, _ = manifest.read_frames(self.workdir, record)
        saved = matrix[list(ids)]
        ours = returns.reindex(saved.index)[list(ids)]
        if not (saved.isna().to_numpy() == ours.isna().to_numpy()).all():
            return float("inf")
        gap = (ours - saved).abs().to_numpy()
        return float(np.nanmax(gap)) if np.isfinite(gap).any() else 0.0

    def rehearse(self, ids: Sequence[str]) -> float:
        """The search-period path for `ids`; raises `NotReproduced` unless it matches
        the saved search matrix within `TOLERANCE`. Returns the largest difference."""
        loader = self.loader or CachedRows(DAILY_FILE, COLUMNS)
        rows = sorted_rows(loader(self.config.search_start, self.config.search_end))
        returns, errors = self._returns(build_panel(rows), ids)
        if errors:
            raise NotReproduced(f"variants that cannot be traded on the search period: {errors}")
        gap = self._difference(returns, ids)
        if not gap <= TOLERANCE:
            raise NotReproduced(
                f"the provider's search-period returns differ from the saved matrix by {gap}"
            )
        self.rehearsed = gap
        return gap

    def __call__(self, ids, start, end, access) -> pd.DataFrame:
        last = str(pd.Timestamp(end).date())
        rows = sorted_rows(self.reader(self.config.search_start, last, access))
        returns, errors = self._returns(holdout_panel(rows, access=access), list(ids))
        gap = self._difference(returns.loc[: self.config.search_end], list(ids))
        record = {"search_period_max_difference": gap, "tolerance": TOLERANCE, "errors": errors}
        (self.workdir / REPRODUCTION_FILE).write_text(json.dumps(record) + "\n", encoding="utf-8")
        return returns.loc[pd.Timestamp(start) : pd.Timestamp(end), list(ids)]
