"""Calendar, holiday and weather features for hourly demand.

Everything here is known in advance (the calendar) or can be forecast (the
weather). There are deliberately no lagged-demand features: the model is meant
to be scored on whole weeks it has never seen, where last hour's demand is not
available.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

WEATHER_COLUMNS = ["temp_f", "wet_bulb_f", "rel_humidity", "precip_in"]

#: Features that identify the calendar day itself. A tree model can use them to
#: memorise "what kind of day was day 173". That helps a lot when validation rows
#: are random hours from days the model has already seen, and not at all on a
#: week it has never seen. They are kept out of the default feature set.
DAY_ID_FEATURES = ["month", "day", "doy", "night_doy"]

FEATURES = [
    # raw
    "hour", "dow", "temp_f", "wet_bulb_f", "rel_humidity", "precip_in",
    # calendar
    "weekend", "hour_of_week", "night_dow", "night_hour",
    "sin_doy", "cos_doy",
    # holidays
    "holiday", "day_before_holiday", "day_after_holiday", "days_to_holiday",
    "night_holiday", "night_before_holiday", "year_end_week",
    # daily weather
    "day_precip", "day_temp_mean", "day_temp_min", "day_snow",
]


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def us_federal_holidays(year: int) -> set[dt.date]:
    """Actual dates of the ten classic U.S. federal holidays (not observed dates)."""
    return {
        dt.date(year, 1, 1),                 # New Year's Day
        _nth_weekday(year, 1, 0, 3),         # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),         # Presidents' Day
        _nth_weekday(year, 5, 0, -1),        # Memorial Day
        dt.date(year, 7, 4),                 # Independence Day
        _nth_weekday(year, 9, 0, 1),         # Labor Day
        _nth_weekday(year, 10, 0, 2),        # Columbus Day
        dt.date(year, 11, 11),               # Veterans Day
        _nth_weekday(year, 11, 3, 4),        # Thanksgiving
        dt.date(year, 12, 25),               # Christmas Day
    }


def dst_artifact_hours(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The two local-clock hours each year whose counts are not real demand.

    When clocks spring forward the 02:00 hour does not exist, so almost nothing
    is recorded in it. When they fall back the 01:00 hour happens twice, so it
    holds two hours of trips. U.S. rule since 2007: second Sunday of March,
    first Sunday of November.
    """
    spring = _nth_weekday(year, 3, 6, 2)
    fall = _nth_weekday(year, 11, 6, 1)
    return (pd.Timestamp(spring) + pd.Timedelta(hours=2),
            pd.Timestamp(fall) + pd.Timedelta(hours=1))


def is_dst_artifact(timestamps: pd.Series) -> pd.Series:
    """Boolean mask of rows that fall on a daylight-saving artifact hour."""
    ts = pd.to_datetime(timestamps)
    bad = set()
    for year in ts.dt.year.unique():
        bad.update(dst_artifact_hours(int(year)))
    return ts.isin(bad)


def build_features(df: pd.DataFrame, include_day_ids: bool = False) -> pd.DataFrame:
    """Build the model matrix from a frame with ``timestamp`` and the weather columns.

    Daily weather aggregates are computed over every row passed in, so pass the
    rows to be predicted together with the training rows (the weather for the
    whole day is assumed known or forecast; demand is never used here).
    """
    ts = pd.to_datetime(df["timestamp"])
    X = pd.DataFrame(index=df.index)
    hour, dow = ts.dt.hour, ts.dt.dayofweek
    date = ts.dt.normalize()
    doy = ts.dt.dayofyear

    X["hour"], X["dow"] = hour, dow
    for col in WEATHER_COLUMNS:
        X[col] = df[col].astype(float)

    X["weekend"] = (dow >= 5).astype(int)
    X["hour_of_week"] = dow * 24 + hour

    # People out at 1 a.m. on Saturday belong to Friday night. For hours 0-4 the
    # "night" is the previous calendar day, and the day is re-based to start at 5.
    small_hours = hour < 5
    night_date = date - pd.to_timedelta(small_hours.astype(int), unit="D")
    X["night_dow"] = night_date.dt.dayofweek
    X["night_hour"] = (hour - 5) % 24

    # A smooth yearly cycle instead of the day number itself.
    X["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    X["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    years = range(int(ts.dt.year.min()) - 1, int(ts.dt.year.max()) + 2)
    holidays = pd.DatetimeIndex(sorted(pd.Timestamp(d) for y in years for d in us_federal_holidays(y)))
    one_day = pd.Timedelta(days=1)
    X["holiday"] = date.isin(holidays).astype(int)
    X["day_before_holiday"] = (date + one_day).isin(holidays).astype(int)
    X["day_after_holiday"] = (date - one_day).isin(holidays).astype(int)
    gap = np.abs(date.values[:, None] - holidays.values[None, :]).min(axis=1)
    X["days_to_holiday"] = np.minimum(gap / np.timedelta64(1, "D"), 7).astype(int)
    X["night_holiday"] = night_date.isin(holidays).astype(int)
    X["night_before_holiday"] = (night_date + one_day).isin(holidays).astype(int)
    X["year_end_week"] = ((ts.dt.month == 12) & (ts.dt.day >= 22)).astype(int)

    snow = df["precip_in"].astype(float) * (df["temp_f"].astype(float) <= 33)
    X["day_precip"] = df["precip_in"].astype(float).groupby(date).transform("sum")
    X["day_temp_mean"] = df["temp_f"].astype(float).groupby(date).transform("mean")
    X["day_temp_min"] = df["temp_f"].astype(float).groupby(date).transform("min")
    X["day_snow"] = snow.groupby(date).transform("sum")

    if include_day_ids:
        X["month"], X["day"], X["doy"] = ts.dt.month, ts.dt.day, doy
        X["night_doy"] = night_date.dt.dayofyear
        return X[FEATURES + DAY_ID_FEATURES]
    return X[FEATURES]
