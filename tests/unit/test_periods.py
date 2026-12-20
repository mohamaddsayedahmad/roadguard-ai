"""Year windows: exclusions, splits, regime flag and balancing weights.

The frames here are tiny hand-made inputs, never data.
"""

import numpy as np
import pandas as pd
import pytest

from roadguard.periods import Window, load_window


def _weekly(start="2016-01-04", end="2024-07-15"):
    return pd.Series(pd.date_range(start, end, freq="W-MON"))


def test_configured_windows_load_and_are_consistent():
    ext, classic = load_window("extended"), load_window("classic")
    assert load_window().name == "extended"
    assert ext.has_regime and not classic.has_regime
    assert ext.exclude == ((pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")),)
    assert classic.label("test") == "2019"
    assert ext.label("test") == "Jul 2023 - Jul 2024"
    with pytest.raises(KeyError):
        load_window("nope")


def test_masks_drop_2020_and_keep_splits_apart():
    w = load_window("extended")
    t = _weekly()
    m = w.masks(t)
    assert not (m["train"] & (t.dt.year == 2020)).any()
    assert not (m["test"] & (t.dt.year == 2020)).any()
    assert (m["train"] & (t.dt.year == 2021)).any()
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (m[a] & m[b]).any()
    assert (m["trainval"] == (m["train"] | m["val"])).all()
    assert t[m["test"]].min() >= pd.Timestamp("2023-07-17")


def test_classic_window_matches_old_split():
    w = load_window("classic")
    t = _weekly(end="2019-12-23")
    m = w.masks(t)
    assert t[m["train"]].max() < pd.Timestamp("2018-01-01")
    assert set(t[m["test"]].dt.year) == {2019}
    assert w.weights(t) is None


def test_balanced_weights_give_each_regime_equal_total():
    w = load_window("extended")
    t = _weekly()
    t = t[w.masks(t)["trainval"]]
    wts = w.weights(t)
    post = (t >= w.regime_break).to_numpy()
    assert np.isclose(wts[post].sum(), wts[~post].sum())
    assert (wts[~post] == 1).all()


def test_window_rejects_overlapping_periods():
    ts = pd.Timestamp
    with pytest.raises(ValueError):
        Window("bad", ts("2016-01-01"), ts("2020-01-01"), (ts("2019-01-01"), ts("2019-06-01")),
               (ts("2018-01-01"), ts("2020-01-01")))


def test_weekly_rows_must_lie_wholly_inside_the_window():
    """The week of 2019-12-30 is mostly 2020: never in the 2019 test or extended training."""
    from roadguard.periods import WEEK

    t = _weekly()
    edge = t == pd.Timestamp("2019-12-30")
    assert edge.any()
    classic = load_window("classic").masks(t, WEEK)
    assert not (classic["test"] & edge).any()
    assert classic["test"].sum() == 51  # 2019-01-07 .. 2019-12-23
    extended = load_window("extended").masks(t, WEEK)
    assert not (extended["trainval"] & edge).any()
    # Rows that are points in time keep the old behaviour.
    assert load_window("classic").masks(t)["test"][edge].all()
