"""A small Prophet-style forecaster built on numpy least squares.

Prophet is not installed here, so this module implements the same additive
structure it uses:

    y(t) = g(t) + s_daily(t) + s_weekly(t) + error

- g(t): piecewise-linear trend with evenly spaced changepoints (hinge terms)
- s(t): Fourier series for the daily and weekly cycles
- fitted by ridge regression, with a penalty on the changepoint slopes so the
  trend stays smooth (Prophet's prior on rate changes plays the same role)

The prediction interval is yhat +/- z * residual sd, like Prophet's
uncertainty band but without the trend simulation.

Sensor history usually contains the very anomalies we want to find, and a
least-squares fit bends towards them. With `robust_passes` > 0 the model is
refitted after dropping readings whose residual is more than `trim_z` robust
standard deviations out, and the residual sd is estimated from the MAD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fourier_terms(t_days: np.ndarray, period_days: float, order: int) -> np.ndarray:
    cols = []
    for k in range(1, order + 1):
        x = 2 * np.pi * k * t_days / period_days
        cols += [np.sin(x), np.cos(x)]
    return np.column_stack(cols) if cols else np.empty((len(t_days), 0))


class FourierForecaster:
    def __init__(self, daily_order: int = 4, weekly_order: int = 3,
                 n_changepoints: int = 8, changepoint_penalty: float = 10.0,
                 interval_z: float = 3.0, robust_passes: int = 1, trim_z: float = 3.0):
        self.daily_order = daily_order
        self.weekly_order = weekly_order
        self.n_changepoints = n_changepoints
        self.changepoint_penalty = changepoint_penalty
        self.interval_z = interval_z
        self.robust_passes = robust_passes
        self.trim_z = trim_z

    # -- design matrix -------------------------------------------------------
    def _t(self, timestamps) -> np.ndarray:
        ts = pd.DatetimeIndex(timestamps)
        return ((ts - self.t0_) / pd.Timedelta(days=1)).to_numpy(dtype=float)

    def _design(self, t: np.ndarray) -> np.ndarray:
        hinges = np.maximum(0.0, t[:, None] - self.changepoints_[None, :])
        return np.column_stack([
            np.ones_like(t), t, hinges,
            fourier_terms(t, 1.0, self.daily_order),
            fourier_terms(t, 7.0, self.weekly_order),
        ])

    # -- fit / predict -------------------------------------------------------
    def fit(self, timestamps, y) -> "FourierForecaster":
        y = np.asarray(y, dtype=float)
        self.t0_ = pd.DatetimeIndex(timestamps)[0]
        t = self._t(timestamps)
        # changepoints over the first 80% of history, as Prophet does
        self.changepoints_ = np.linspace(t[0], t[0] + 0.8 * (t[-1] - t[0]),
                                         self.n_changepoints + 2)[1:-1]
        X = self._design(t)
        penalty = np.zeros(X.shape[1])
        penalty[2:2 + self.n_changepoints] = self.changepoint_penalty
        keep = np.ones(len(y), dtype=bool)
        for _ in range(1 + self.robust_passes):
            Xk = X[keep]
            self.coef_ = np.linalg.solve(Xk.T @ Xk + np.diag(penalty), Xk.T @ y[keep])
            resid = y - X @ self.coef_
            centre = np.median(resid[keep])
            sd = 1.4826 * np.median(np.abs(resid[keep] - centre))
            keep = np.abs(resid - centre) <= self.trim_z * sd
        self.resid_sd_ = float(sd) if self.robust_passes else float(np.std(resid))
        self.n_trimmed_ = int((~keep).sum())
        return self

    def predict(self, timestamps) -> pd.DataFrame:
        t = self._t(timestamps)
        yhat = self._design(t) @ self.coef_
        band = self.interval_z * self.resid_sd_
        return pd.DataFrame({"yhat": yhat, "yhat_lower": yhat - band, "yhat_upper": yhat + band},
                            index=pd.DatetimeIndex(timestamps))
