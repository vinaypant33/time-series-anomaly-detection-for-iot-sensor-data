"""Anomaly detectors. Each one scores a single series: higher score = more anomalous.

All detectors share one interface:

    det.score(timestamps, values) -> np.ndarray of scores
    det.flag(timestamps, values)  -> np.ndarray of bools
"""
from __future__ import annotations

import numpy as np

from .decompose import decompose
from .forecast import FourierForecaster


def robust_z(x: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD): a z-score that anomalies cannot inflate."""
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / (mad if mad > 0 else (np.std(x) or 1.0))


def residuals(timestamps, values, method: str = "forecast", period: int = 96) -> np.ndarray:
    """Residual of each reading against the expected seasonal pattern."""
    values = np.asarray(values, dtype=float)
    if method == "forecast":
        model = FourierForecaster().fit(timestamps, values)
        return values - model.predict(timestamps)["yhat"].to_numpy()
    if method == "decompose":
        return decompose(values, period).resid
    raise ValueError(f"unknown residual method {method!r}")


class ResidualDetector:
    """Flag readings whose robust z-score of the residual exceeds a threshold."""

    name = "residual"

    def __init__(self, method: str = "forecast", threshold: float = 4.0, period: int = 96):
        self.method = method
        self.threshold = threshold
        self.period = period

    def score(self, timestamps, values) -> np.ndarray:
        return np.abs(robust_z(residuals(timestamps, values, self.method, self.period)))

    def flag(self, timestamps, values) -> np.ndarray:
        return self.score(timestamps, values) > self.threshold
