"""Model definitions: one gradient-boosted point model and quantile models."""
from __future__ import annotations

import lightgbm as lgb

POINT_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.04,
    num_leaves=31,
    min_child_samples=5,
    subsample=0.8,
    subsample_freq=1,
    verbose=-1,
)

QUANTILE_PARAMS = dict(POINT_PARAMS, n_estimators=800)


def point_model(seed: int = 0, **overrides) -> lgb.LGBMRegressor:
    """Squared-error model for the expected number of trips in an hour."""
    return lgb.LGBMRegressor(**{**POINT_PARAMS, "random_state": seed, **overrides})


def quantile_model(alpha: float, seed: int = 0, **overrides) -> lgb.LGBMRegressor:
    """Pinball-loss model for the ``alpha`` quantile of trips in an hour."""
    params = {**QUANTILE_PARAMS, "objective": "quantile", "alpha": alpha,
              "random_state": seed, **overrides}
    return lgb.LGBMRegressor(**params)
