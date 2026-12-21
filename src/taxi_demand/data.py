"""Loading, checking and cleaning hourly data, and a synthetic sample generator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import WEATHER_COLUMNS, dst_artifact_hours, is_dst_artifact, us_federal_holidays

REQUIRED_COLUMNS = ["timestamp", "trips", *WEATHER_COLUMNS]


def load_hourly(path: str) -> pd.DataFrame:
    """Read an hourly CSV and check it has the expected shape.

    ``trips`` may be empty on rows that are to be forecast.
    """
    df = pd.read_csv(path, parse_dates=["timestamp"])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df["timestamp"].duplicated().any():
        raise ValueError("duplicate timestamps")
    if df[WEATHER_COLUMNS].isna().any().any():
        raise ValueError("weather columns contain missing values")
    if (df["trips"].dropna() < 0).any():
        raise ValueError("negative trip counts")
    return df.sort_values("timestamp").reset_index(drop=True)


def drop_dst_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the two hours a year whose counts are produced by the clock change."""
    return df.loc[~is_dst_artifact(df["timestamp"])].reset_index(drop=True)


def make_synthetic(year: int = 2018, seed: int = 0) -> pd.DataFrame:
    """One synthetic year of hourly trips and weather with the same schema as the real data.

    It is built so that the things that matter in the real data are present:
    an hour-of-week profile with weekday commuting peaks and weekend late
    nights, a yearly cycle, holidays, rain and snow effects, a demand shock
    that is shared by all hours of a day and persists across days, and the two
    daylight-saving artifact hours. The numbers are made up.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    hour, dow, doy = ts.hour.to_numpy(), ts.dayofweek.to_numpy(), ts.dayofyear.to_numpy()
    n, n_days = len(ts), len(ts) // 24
    day_index = np.arange(n) // 24

    # weather: yearly and daily temperature cycles plus slow-moving noise
    front = np.zeros(n_days)
    for d in range(1, n_days):
        front[d] = 0.8 * front[d - 1] + rng.normal(0, 5)
    temp = (55 - 23 * np.cos(2 * np.pi * (doy - 20) / 365.25)
            + 7 * np.sin(2 * np.pi * (hour - 9) / 24) + front[day_index] + rng.normal(0, 1.5, n))
    wet_day = rng.random(n_days) < 0.28
    raining = wet_day[day_index] & (rng.random(n) < 0.35)
    precip = np.where(raining, rng.gamma(1.2, 0.06, n), 0.0).round(2)
    humidity = np.clip(58 + 25 * raining - 0.25 * (temp - 55) + rng.normal(0, 9, n), 15, 100)
    wet_bulb = temp - (100 - humidity) / 5.5

    # hour-of-week profile
    weekday = dow < 5
    commute = (np.exp(-0.5 * ((hour - 8.5) / 1.6) ** 2) * 0.75
               + np.exp(-0.5 * ((hour - 18.5) / 2.4) ** 2) * 1.0)
    midday = 0.55 * np.exp(-0.5 * ((hour - 13) / 4.0) ** 2)
    late_night = np.exp(-0.5 * (np.minimum(hour, 24 - hour) / 2.0) ** 2)
    night_out = np.isin(dow, [5, 6]) & (hour < 5) | np.isin(dow, [4, 5]) & (hour >= 21)
    profile = 0.18 + midday + np.where(weekday, commute, 0.35 * commute) + 0.75 * late_night * night_out
    profile *= np.where(dow == 6, 0.85, 1.0)

    season = 1 + 0.06 * np.cos(2 * np.pi * (doy - 75) / 365.25)

    holidays = {pd.Timestamp(d).dayofyear for d in us_federal_holidays(year)}
    is_holiday = np.isin(doy, list(holidays))
    holiday_effect = np.where(is_holiday, 0.72, 1.0) * np.where((ts.month == 12) & (ts.day >= 24), 0.82, 1.0)

    snow = precip * (temp <= 33)
    day_snow = pd.Series(snow).groupby(day_index).transform("sum").to_numpy()
    weather_effect = (1 + 0.9 * precip) * np.exp(-1.2 * np.minimum(day_snow, 0.8)) \
        * (1 + 0.03 * (temp < 25) + 0.03 * (temp > 88))

    # a demand shock shared by every hour of a day, persisting from day to day
    shock = np.zeros(n_days)
    for d in range(1, n_days):
        shock[d] = 0.6 * shock[d - 1] + rng.normal(0, 0.055)
    noise = np.exp(shock[day_index] + rng.normal(0, 0.035, n))

    trips = 9500 * profile * season * holiday_effect * weather_effect * noise
    df = pd.DataFrame({
        "timestamp": ts,
        "trips": np.round(trips).astype(int),
        "temp_f": temp.round(0),
        "wet_bulb_f": wet_bulb.round(0),
        "rel_humidity": humidity.round(0),
        "precip_in": precip,
    })
    spring, fall = dst_artifact_hours(year)
    df.loc[df["timestamp"] == spring, "trips"] = 3
    df.loc[df["timestamp"] == fall, "trips"] *= 2
    return df
