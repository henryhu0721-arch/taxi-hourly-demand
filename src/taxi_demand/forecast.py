"""Fit on the labelled hours and forecast the unlabelled ones, with a calibrated band."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import drop_dst_artifacts
from .features import build_features
from .intervals import conformal_offset, split_calibration
from .model import point_model, quantile_model


def fit_and_forecast(df: pd.DataFrame, coverage: float = 0.8, seed: int = 0,
                     **model_overrides) -> pd.DataFrame:
    """Forecast every row whose ``trips`` is missing.

    Returns one row per forecast hour with the expected trips, the median and a
    band meant to contain the actual value ``coverage`` of the time. The band's
    width is set on whole weeks that the quantile models did not train on.
    """
    df = drop_dst_artifacts(df)
    X = build_features(df)
    known = df["trips"].notna().to_numpy()
    if known.all():
        raise ValueError("nothing to forecast: no rows with missing trips")
    y = df.loc[known, "trips"].to_numpy(float)
    X_known, X_new = X[known], X[~known]

    point = point_model(seed=seed, **model_overrides).fit(X_known, y)

    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    calib = split_calibration(df.loc[known, "timestamp"], "week", seed=seed)
    models = {q: quantile_model(q, seed=seed, **model_overrides).fit(X_known[~calib], y[~calib])
              for q in (lo_q, 0.5, hi_q)}
    offset = conformal_offset(y[calib], models[lo_q].predict(X_known[calib]),
                              models[hi_q].predict(X_known[calib]), coverage)

    return pd.DataFrame({
        "timestamp": df.loc[~known, "timestamp"].to_numpy(),
        "expected_trips": np.maximum(point.predict(X_new), 0).round(0),
        "median_trips": np.maximum(models[0.5].predict(X_new), 0).round(0),
        "lower": np.maximum(models[lo_q].predict(X_new) - offset, 0).round(0),
        "upper": (models[hi_q].predict(X_new) + offset).round(0),
    })
