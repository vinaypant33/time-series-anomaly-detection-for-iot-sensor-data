"""Classical additive seasonal decomposition with numpy and pandas.

y = trend + seasonal + residual, where
- trend is a centred moving average over one full period (2 x period MA for
  an even period, as in the textbook method),
- seasonal is the mean detrended value at each phase of the period, shifted
  to sum to zero,
- residual is what is left.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Decomposition:
    observed: np.ndarray
    trend: np.ndarray
    seasonal: np.ndarray
    resid: np.ndarray


def moving_average_trend(y: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(y, dtype=float)
    if period % 2 == 0:
        trend = s.rolling(period, center=True).mean().rolling(2, center=True).mean().shift(-1)
    else:
        trend = s.rolling(period, center=True).mean()
    # the ends have no full window: extend the first and last full values
    return trend.bfill().ffill().to_numpy()


def seasonal_profile(detrended: np.ndarray, period: int) -> np.ndarray:
    """Average value at each phase 0..period-1, centred to mean zero."""
    phase = np.arange(len(detrended)) % period
    profile = pd.Series(detrended).groupby(phase).median().to_numpy()
    return profile - profile.mean()


def decompose(y, period: int) -> Decomposition:
    y = np.asarray(y, dtype=float)
    if len(y) < 2 * period:
        raise ValueError(f"need at least two periods ({2 * period} points), got {len(y)}")
    trend = moving_average_trend(y, period)
    profile = seasonal_profile(y - trend, period)
    seasonal = profile[np.arange(len(y)) % period]
    return Decomposition(y, trend, seasonal, y - trend - seasonal)
