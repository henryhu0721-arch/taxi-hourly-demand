import datetime as dt

import numpy as np
import pandas as pd

from taxi_demand.features import (DAY_ID_FEATURES, FEATURES, build_features, dst_artifact_hours,
                                  is_dst_artifact, us_federal_holidays)


def test_holidays_2018():
    assert us_federal_holidays(2018) == {
        dt.date(2018, 1, 1), dt.date(2018, 1, 15), dt.date(2018, 2, 19), dt.date(2018, 5, 28),
        dt.date(2018, 7, 4), dt.date(2018, 9, 3), dt.date(2018, 10, 8), dt.date(2018, 11, 11),
        dt.date(2018, 11, 22), dt.date(2018, 12, 25),
    }


def test_memorial_day_is_the_last_monday_even_when_may_has_five():
    assert dt.date(2021, 5, 31) in us_federal_holidays(2021)
    assert dt.date(2024, 5, 27) in us_federal_holidays(2024)


def test_dst_hours():
    assert dst_artifact_hours(2018) == (pd.Timestamp("2018-03-11 02:00"), pd.Timestamp("2018-11-04 01:00"))
    assert dst_artifact_hours(2024) == (pd.Timestamp("2024-03-10 02:00"), pd.Timestamp("2024-11-03 01:00"))


def test_dst_mask_flags_exactly_two_hours_a_year(year):
    full = pd.Series(pd.date_range("2018-01-01", "2018-12-31 23:00", freq="h"))
    assert is_dst_artifact(full).sum() == 2
    assert is_dst_artifact(year["timestamp"]).sum() == 0


def test_feature_matrix_is_complete(year):
    X = build_features(year)
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()
    assert len(X) == len(year)


def test_day_ids_are_opt_in(year):
    assert not set(DAY_ID_FEATURES) & set(build_features(year).columns)
    assert set(DAY_ID_FEATURES) <= set(build_features(year, include_day_ids=True).columns)


def test_small_hours_belong_to_the_night_before():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2018-06-09 01:00", "2018-06-09 05:00", "2018-07-05 02:00", "2018-07-04 02:00"]),
        "temp_f": 70.0, "wet_bulb_f": 60.0, "rel_humidity": 50.0, "precip_in": 0.0,
    })
    X = build_features(df)
    # 1 a.m. Saturday is Friday night; 5 a.m. Saturday starts Saturday
    assert X["dow"].tolist()[:2] == [5, 5]
    assert X["night_dow"].tolist()[:2] == [4, 5]
    assert X["night_hour"].tolist()[:2] == [20, 0]
    # 2 a.m. on July 5 is still the night of the Fourth; 2 a.m. on July 4 is the night before it
    assert X["night_holiday"].tolist()[2:] == [1, 0]
    assert X["night_before_holiday"].tolist()[2:] == [0, 1]


def test_holiday_distance(year):
    X = build_features(year)
    ts = year["timestamp"]
    assert X.loc[ts == "2018-07-04 12:00", "holiday"].item() == 1
    assert X.loc[ts == "2018-07-03 12:00", "day_before_holiday"].item() == 1
    assert X.loc[ts == "2018-07-05 12:00", "day_after_holiday"].item() == 1
    assert X.loc[ts == "2018-07-06 12:00", "days_to_holiday"].item() == 2
    assert X["days_to_holiday"].max() == 7


def test_daily_weather_is_constant_within_a_day(year):
    X = build_features(year)
    per_day = X.groupby(year["timestamp"].dt.normalize())["day_temp_mean"].nunique()
    assert (per_day == 1).all()
    one_day = year["timestamp"].dt.normalize() == "2018-03-02"
    assert np.isclose(X.loc[one_day, "day_precip"].iloc[0], year.loc[one_day, "precip_in"].sum())
