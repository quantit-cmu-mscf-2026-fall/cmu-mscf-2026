from __future__ import annotations

import pandas as pd
import pytest

from capstone import gate
from capstone.data import FF5_MOMENTUM_COLUMNS
from capstone.pipeline import stage3
from capstone.pipeline.config import Stage3Settings

DATES = pd.bdate_range("2015-01-01", periods=300)


def test_no_factors_is_no_frame():
    assert stage3.factor_frame(Stage3Settings("none"), DATES) is None


def test_the_synthetic_frame_is_seeded_and_on_the_search_dates():
    one = stage3.factor_frame(Stage3Settings("synthetic", seed=3), DATES)
    again = stage3.factor_frame(Stage3Settings("synthetic", seed=3), DATES)
    other = stage3.factor_frame(Stage3Settings("synthetic", seed=4), DATES)
    assert list(one.columns) == FF5_MOMENTUM_COLUMNS and one.index.equals(DATES)
    assert (one["RF"] == 0).all()
    assert gate.factors_frame_digest(one) == gate.factors_frame_digest(again)
    assert gate.factors_frame_digest(one) != gate.factors_frame_digest(other)


def test_french_factors_are_cut_to_the_search_dates(monkeypatch):
    history = stage3.factor_frame(
        Stage3Settings("synthetic"), pd.bdate_range("2014-01-01", "2016-12-30")
    )
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    got = stage3.factor_frame(Stage3Settings("ff5_momentum"), DATES)
    pd.testing.assert_frame_equal(got, history.loc[DATES], check_freq=False)


def test_a_search_date_without_a_factor_row_is_refused(monkeypatch):
    history = stage3.factor_frame(Stage3Settings("synthetic"), DATES).drop(DATES[10])
    monkeypatch.setattr(stage3, "load_ff5_momentum", lambda: history)
    with pytest.raises(ValueError, match="lack 1 of the 300"):
        stage3.factor_frame(Stage3Settings("ff5_momentum"), DATES)
