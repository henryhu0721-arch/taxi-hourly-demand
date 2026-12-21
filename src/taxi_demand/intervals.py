"""Prediction intervals: quantile models plus a conformal correction.

Quantile regression gives a P10 and a P90 for every hour, but nothing forces
80% of future hours to land between them. Conformalized quantile regression
(Romano, Patterson and Candes, 2019) fixes the width with one number: hold out
a calibration set, measure how far outside the band the actuals fall, and widen
(or narrow) the band by the right quantile of those misses.

The guarantee only holds if the calibration data looks like the data being
forecast. So the calibration set here is made of whole weeks, for the same
reason the validation is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import quantile_model
from .validate import block_ids, labelled_matrix, make_splits


def conformal_offset(actual, lower, upper, coverage: float = 0.8) -> float:
    """Amount to add to both sides of the band so it covers ``coverage`` of the calibration set.

    The score of a point is how far it lies outside the band (negative if it is
    inside). The offset is the k-th smallest score with k = ceil((n + 1) * coverage),
    which is the usual finite-sample correction.
    """
    actual, lower, upper = (np.asarray(a, float) for a in (actual, lower, upper))
    scores = np.sort(np.maximum(lower - actual, actual - upper))
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * coverage)))
    return float(scores[k - 1])


def interval_coverage(actual, lower, upper) -> float:
    actual, lower, upper = (np.asarray(a, float) for a in (actual, lower, upper))
    return float(np.mean((actual >= lower) & (actual <= upper)))


def split_calibration(timestamps: pd.Series, how: str = "week", fraction: float = 0.25,
                      seed: int = 0) -> np.ndarray:
    """Boolean mask of rows set aside for calibration.

    ``how="week"`` sets aside whole weeks; ``how="hour"`` sets aside random
    hours and is only here to show that it does not work.
    """
    rng = np.random.default_rng(seed)
    if how == "hour":
        return rng.random(len(timestamps)) < fraction
    groups = block_ids(timestamps, how)
    unique = np.unique(groups)
    chosen = rng.choice(unique, size=max(1, round(fraction * len(unique))), replace=False)
    return np.isin(groups, chosen)


@dataclass
class IntervalResult:
    summary: pd.DataFrame       # rows: raw / calibrated; columns: coverage, below, above, relative_width
    predictions: pd.DataFrame   # timestamp, actual, p10, p50, p90, lower, upper
    offsets: list[float]


def backtest_intervals(df: pd.DataFrame, coverage: float = 0.8, scheme: str = "week",
                       calibrate_on: str = "week", n_splits: int = 5, seed: int = 2026,
                       **model_overrides) -> IntervalResult:
    """Out-of-fold coverage of the band before and after the conformal correction."""
    X, df = labelled_matrix(df)
    y = df["trips"].to_numpy(float)
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    cols = ["p_lo", "p50", "p_hi", "lower", "upper"]
    out = pd.DataFrame(np.zeros((len(y), len(cols))), columns=cols)
    offsets = []

    for fold, (train_idx, valid_idx) in enumerate(make_splits(df["timestamp"], scheme, n_splits, seed)):
        calib = split_calibration(df["timestamp"].iloc[train_idx], calibrate_on, seed=seed + fold)
        fit_idx, cal_idx = train_idx[~calib], train_idx[calib]
        models = {q: quantile_model(q, **model_overrides).fit(X.iloc[fit_idx], y[fit_idx])
                  for q in (lo_q, 0.5, hi_q)}
        offset = conformal_offset(y[cal_idx], models[lo_q].predict(X.iloc[cal_idx]),
                                  models[hi_q].predict(X.iloc[cal_idx]), coverage)
        offsets.append(offset)
        p_lo, p_hi = models[lo_q].predict(X.iloc[valid_idx]), models[hi_q].predict(X.iloc[valid_idx])
        out.loc[valid_idx, "p_lo"], out.loc[valid_idx, "p_hi"] = p_lo, p_hi
        out.loc[valid_idx, "p50"] = models[0.5].predict(X.iloc[valid_idx])
        out.loc[valid_idx, "lower"] = np.maximum(p_lo - offset, 0)
        out.loc[valid_idx, "upper"] = p_hi + offset

    def describe(lower, upper):
        return {
            "coverage": interval_coverage(y, lower, upper),
            "below": float(np.mean(y < lower)),
            "above": float(np.mean(y > upper)),
            "relative_width": float(np.mean(upper - lower) / np.mean(y)),
        }

    summary = pd.DataFrame({
        "raw quantiles": describe(out["p_lo"], out["p_hi"]),
        "calibrated": describe(out["lower"], out["upper"]),
    }).T
    predictions = pd.concat([pd.DataFrame({"timestamp": df["timestamp"], "actual": y}), out], axis=1)
    return IntervalResult(summary, predictions, offsets)
