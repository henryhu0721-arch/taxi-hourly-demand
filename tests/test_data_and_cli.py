import numpy as np
import pandas as pd
import pytest

from taxi_demand.cli import main
from taxi_demand.data import REQUIRED_COLUMNS, drop_dst_artifacts, load_hourly, make_synthetic
from taxi_demand.forecast import fit_and_forecast


def test_synthetic_year_is_complete_and_reproducible():
    a, b = make_synthetic(2018, seed=0), make_synthetic(2018, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == REQUIRED_COLUMNS
    assert len(a) == 8760 and a["timestamp"].is_unique
    assert (a["trips"] >= 0).all() and a["rel_humidity"].between(0, 100).all()


def test_synthetic_year_contains_the_dst_artifacts():
    df = make_synthetic(2018, seed=0)
    assert df.loc[df["timestamp"] == "2018-03-11 02:00", "trips"].item() < 10
    assert len(drop_dst_artifacts(df)) == 8758


def test_bundled_sample_matches_the_generator():
    bundled, fresh = load_hourly("data/sample_hourly.csv"), make_synthetic(2018, seed=0)
    assert (bundled["timestamp"] == fresh["timestamp"]).all()
    # allow for last-digit differences in floating-point maths between platforms
    for column in REQUIRED_COLUMNS[1:]:
        assert np.allclose(bundled[column], fresh[column], rtol=1e-3, atol=1.0), column


def test_loader_rejects_bad_files(tmp_path):
    df = make_synthetic(2018, seed=0).head(48)
    df.drop(columns="temp_f").to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_hourly(tmp_path / "missing.csv")
    pd.concat([df, df.head(1)]).to_csv(tmp_path / "dupes.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_hourly(tmp_path / "dupes.csv")


def test_forecast_fills_exactly_the_missing_hours(quarter):
    df = quarter.copy()
    hidden = df["timestamp"] >= "2018-03-26"            # hide the last week
    truth = df.loc[hidden, "trips"].to_numpy()
    df.loc[hidden, "trips"] = np.nan
    out = fit_and_forecast(df, n_estimators=150)
    assert len(out) == hidden.sum()
    assert (out["lower"] <= out["median_trips"]).all() and (out["median_trips"] <= out["upper"]).all()
    assert np.abs(out["expected_trips"] - truth).sum() / truth.sum() < 0.25


def test_forecast_needs_something_to_forecast(quarter):
    with pytest.raises(ValueError, match="nothing to forecast"):
        fit_and_forecast(quarter, n_estimators=10)


def test_cli_backtest_and_forecast(quarter, tmp_path, capsys):
    df = quarter.copy()
    df.loc[df["timestamp"] >= "2018-03-26", "trips"] = np.nan
    path = tmp_path / "hours.csv"
    df.to_csv(path, index=False)
    main(["backtest", "--data", str(path), "--trees", "50"])
    printed = capsys.readouterr().out
    assert "whole weeks" in printed and "calibrated" in printed
    main(["forecast", "--data", str(path), "--out", str(tmp_path / "f.csv"), "--trees", "50"])
    assert len(pd.read_csv(tmp_path / "f.csv")) == 168
