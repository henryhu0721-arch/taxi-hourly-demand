"""Validation schemes and the point-forecast backtest.

The same model is scored three ways. The only thing that changes is what is
hidden from it during training:

* ``hour``  - random hours (ordinary shuffled K-fold)
* ``day``   - whole calendar days
* ``week``  - whole calendar weeks

Hourly demand is strongly correlated within a day: a busy evening is a busy
evening for every hour in it. With random hours held out, the model has seen
the neighbouring hours of the same day, so the score measures how well it fills
gaps, not how well it forecasts a period it has not seen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .features import build_features
from .model import point_model

SCHEMES = ("hour", "day", "week")
_MONDAY = pd.Timestamp("1970-01-05")


def rmse(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def wape(actual, predicted) -> float:
    """Weighted absolute percentage error: total absolute error over total demand."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.abs(actual - predicted).sum() / np.abs(actual).sum())


def bias(actual, predicted) -> float:
    """Relative error of the total: positive means the forecast is too high."""
    return float(np.sum(predicted) / np.sum(actual) - 1)


def block_ids(timestamps: pd.Series, block: str) -> np.ndarray:
    """Integer id of the day or Monday-to-Sunday week each timestamp falls in."""
    days = (pd.to_datetime(timestamps).dt.normalize() - _MONDAY).dt.days.to_numpy()
    if block == "day":
        return days
    if block == "week":
        return days // 7
    raise ValueError(f"unknown block {block!r}")


def make_splits(timestamps: pd.Series, scheme: str, n_splits: int = 5, seed: int = 2026):
    """Train/validation index pairs for one of the three schemes."""
    n = len(timestamps)
    if scheme == "hour":
        return list(KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(n)))
    groups = block_ids(timestamps, scheme)
    return list(GroupKFold(n_splits).split(np.zeros(n), groups=groups))


def hour_of_week_baseline(X_train: pd.DataFrame, y_train: np.ndarray, X_valid: pd.DataFrame) -> np.ndarray:
    """Seasonal-naive benchmark: the training mean for that hour of the week."""
    table = pd.Series(y_train).groupby(X_train["hour_of_week"].to_numpy()).mean()
    return X_valid["hour_of_week"].map(table).fillna(float(np.mean(y_train))).to_numpy()


def labelled_matrix(df: pd.DataFrame, include_day_ids: bool = False):
    """Features for the rows that have a trip count, built with every row's weather in view."""
    df = df.reset_index(drop=True)
    known = df["trips"].notna().to_numpy()
    X = build_features(df, include_day_ids=include_day_ids)
    return X[known].reset_index(drop=True), df[known].reset_index(drop=True)


@dataclass
class BacktestResult:
    scheme: str
    summary: pd.DataFrame          # one row per model: rmse, wape, bias, per-fold range
    predictions: pd.DataFrame      # timestamp, actual, baseline, model (out of fold)


def backtest(df: pd.DataFrame, scheme: str = "week", n_splits: int = 5,
             include_day_ids: bool = False, seed: int = 2026, **model_overrides) -> BacktestResult:
    """Out-of-fold score of the baseline and the model under one validation scheme.

    ``df`` needs ``timestamp``, ``trips`` and the weather columns, with
    daylight-saving artifact hours already removed. Rows with missing ``trips``
    are used for the daily weather features and then set aside.
    """
    X, df = labelled_matrix(df, include_day_ids)
    y = df["trips"].to_numpy(float)
    oof = {"baseline": np.zeros(len(y)), "model": np.zeros(len(y))}
    fold_rmse = {"baseline": [], "model": []}

    for train_idx, valid_idx in make_splits(df["timestamp"], scheme, n_splits, seed):
        X_tr, X_va = X.iloc[train_idx], X.iloc[valid_idx]
        oof["baseline"][valid_idx] = hour_of_week_baseline(X_tr, y[train_idx], X_va)
        oof["model"][valid_idx] = point_model(**model_overrides).fit(X_tr, y[train_idx]).predict(X_va)
        for name in oof:
            fold_rmse[name].append(rmse(y[valid_idx], oof[name][valid_idx]))

    summary = pd.DataFrame({
        name: {
            "rmse": rmse(y, pred),
            "wape": wape(y, pred),
            "bias": bias(y, pred),
            "best_fold_rmse": min(fold_rmse[name]),
            "worst_fold_rmse": max(fold_rmse[name]),
        }
        for name, pred in oof.items()
    }).T
    predictions = pd.DataFrame({"timestamp": df["timestamp"], "actual": y, **oof})
    return BacktestResult(scheme, summary, predictions)


def compare_schemes(df: pd.DataFrame, schemes=SCHEMES, **kwargs) -> pd.DataFrame:
    """Model and baseline RMSE under each scheme, side by side."""
    rows = []
    for scheme in schemes:
        s = backtest(df, scheme, **kwargs).summary
        rows.append({
            "held_out": f"random {scheme}s" if scheme == "hour" else f"whole {scheme}s",
            "baseline_rmse": s.loc["baseline", "rmse"],
            "model_rmse": s.loc["model", "rmse"],
            "model_wape": s.loc["model", "wape"],
            "model_bias": s.loc["model", "bias"],
        })
    return pd.DataFrame(rows).set_index("held_out")
