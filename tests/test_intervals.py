import numpy as np
import pytest

from taxi_demand.intervals import (backtest_intervals, conformal_offset, interval_coverage,
                                   split_calibration)
from taxi_demand.validate import block_ids


def test_offset_widens_a_band_that_is_too_narrow():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    lower, upper = np.full(2000, -0.5), np.full(2000, 0.5)       # covers about 38%
    assert interval_coverage(y, lower, upper) < 0.45
    q = conformal_offset(y, lower, upper, coverage=0.8)
    assert q > 0
    assert interval_coverage(y, lower - q, upper + q) == pytest.approx(0.8, abs=0.005)


def test_offset_narrows_a_band_that_is_too_wide():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 2000)
    q = conformal_offset(y, np.full(2000, -5.0), np.full(2000, 5.0), coverage=0.8)
    assert q < 0
    assert interval_coverage(y, -5 - q, 5 + q) == pytest.approx(0.8, abs=0.005)


def test_offset_on_a_hand_checked_case():
    # scores are how far outside the band each point is: [-1, 0, 2, 5]
    y = np.array([5.0, 10.0, 12.0, 15.0])
    lower, upper = np.full(4, 4.0), np.full(4, 10.0)
    # n = 4, coverage 0.5 -> level ceil(5 * 0.5) / 4 = 0.75 -> third smallest score
    assert conformal_offset(y, lower, upper, coverage=0.5) == 2.0


def test_calibration_split_takes_whole_weeks(year):
    mask = split_calibration(year["timestamp"], "week", fraction=0.25, seed=3)
    weeks = block_ids(year["timestamp"], "week")
    assert not set(weeks[mask]) & set(weeks[~mask])
    assert 0.2 < mask.mean() < 0.3


def test_calibration_moves_coverage_towards_nominal(quarter):
    res = backtest_intervals(quarter, coverage=0.8, n_estimators=150)
    raw, cal = res.summary.loc["raw quantiles"], res.summary.loc["calibrated"]
    assert abs(cal["coverage"] - 0.8) < abs(raw["coverage"] - 0.8)
    assert cal["relative_width"] > raw["relative_width"]
    p = res.predictions
    assert (p["lower"] <= p["upper"]).all() and (p["lower"] >= 0).all()
