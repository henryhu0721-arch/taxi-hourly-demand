import numpy as np
import pandas as pd
import pytest

from taxi_demand.validate import (backtest, bias, block_ids, compare_schemes, hour_of_week_baseline,
                                  make_splits, rmse, wape)


def test_metrics():
    assert rmse([1, 2, 3], [1, 2, 5]) == pytest.approx(np.sqrt(4 / 3))
    assert wape([10, 30], [12, 24]) == pytest.approx(0.2)
    assert bias([10, 30], [12, 32]) == pytest.approx(0.1)


def test_week_blocks_run_monday_to_sunday():
    ts = pd.Series(pd.to_datetime(["2018-01-07 23:00", "2018-01-08 00:00", "2018-01-14 23:00", "2018-01-15 00:00"]))
    w = block_ids(ts, "week")
    assert w[0] != w[1] and w[1] == w[2] and w[2] != w[3]


@pytest.mark.parametrize("scheme", ["day", "week"])
def test_blocked_splits_never_share_a_block(year, scheme):
    groups = block_ids(year["timestamp"], scheme)
    seen = np.zeros(len(year), dtype=int)
    for train_idx, valid_idx in make_splits(year["timestamp"], scheme):
        assert not set(groups[train_idx]) & set(groups[valid_idx])
        seen[valid_idx] += 1
    assert (seen == 1).all()          # every hour is validated exactly once


def test_random_splits_do_share_days(year):
    days = block_ids(year["timestamp"], "day")
    train_idx, valid_idx = make_splits(year["timestamp"], "hour")[0]
    shared = set(days[train_idx]) & set(days[valid_idx])
    assert len(shared) > 300          # nearly every validation hour has same-day neighbours in training


def test_baseline_is_the_training_mean_for_that_hour_of_week():
    X_tr = pd.DataFrame({"hour_of_week": [0, 0, 1]})
    X_va = pd.DataFrame({"hour_of_week": [0, 1, 2]})
    pred = hour_of_week_baseline(X_tr, np.array([10.0, 20.0, 40.0]), X_va)
    assert pred.tolist() == [15.0, 40.0, pytest.approx(70 / 3)]   # unseen slot falls back to the overall mean


def test_backtest_beats_baseline_on_unseen_weeks(quarter):
    res = backtest(quarter, "week", n_estimators=150)
    assert res.summary.loc["model", "rmse"] < res.summary.loc["baseline", "rmse"]
    assert len(res.predictions) == len(quarter)
    assert abs(res.summary.loc["model", "bias"]) < 0.05


def test_random_holdout_flatters_the_model(quarter):
    table = compare_schemes(quarter, n_estimators=150)
    assert list(table.index) == ["random hours", "whole days", "whole weeks"]
    assert table.loc["random hours", "model_rmse"] < table.loc["whole weeks", "model_rmse"]


def test_unlabelled_rows_are_not_scored(quarter):
    df = quarter.copy()
    df.loc[df.index[::10], "trips"] = np.nan
    res = backtest(df, "week", n_estimators=50)
    assert len(res.predictions) == df["trips"].notna().sum()
