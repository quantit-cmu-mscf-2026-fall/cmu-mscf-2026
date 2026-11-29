"""Stage 3's factor frame for a run (`[stage3] factors` in the config).

`factor_frame` gives the daily FF5 + Momentum frame on the search dates the
gate's matrix has, the frame whose digest a registration records
(`gate.factors_frame_digest`) and that `gate.run_gate` checks it is handed:
"ff5_momentum" is Ken French's (`data.load_ff5_momentum`), "synthetic" is
seeded noise for tests, "none" is no frame (stage 3 not measured). Every date
needs a complete factor row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capstone.data import FF5_MOMENTUM_COLUMNS, FF5_MOMENTUM_REGRESSORS, load_ff5_momentum
from capstone.pipeline.config import Stage3Settings

__all__ = ["SYNTHETIC_VOL", "factor_frame"]

SYNTHETIC_VOL = 0.01


def factor_frame(settings: Stage3Settings, dates: pd.DatetimeIndex) -> pd.DataFrame | None:
    """The frame on `dates` (the search period's), or None for "none"."""
    if settings.factors == "none":
        return None
    dates = pd.DatetimeIndex(dates)
    if settings.factors == "synthetic":
        rng = np.random.default_rng(settings.seed)
        frame = pd.DataFrame(
            rng.normal(0.0, SYNTHETIC_VOL, (len(dates), len(FF5_MOMENTUM_REGRESSORS))),
            index=dates,
            columns=FF5_MOMENTUM_REGRESSORS,
        )
        frame["RF"] = 0.0
        return frame[FF5_MOMENTUM_COLUMNS]
    frame = load_ff5_momentum().reindex(dates)
    missing = frame[FF5_MOMENTUM_REGRESSORS].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            f"the factors lack {int(missing.sum())} of the {len(dates)} search dates "
            f"(first: {dates[missing.to_numpy()][0].date()}): stage 3 needs every one"
        )
    return frame
