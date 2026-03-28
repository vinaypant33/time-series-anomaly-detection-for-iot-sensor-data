"""Anomaly detectors. Each one scores a single series: higher score = more anomalous.

All detectors share one interface:

    det.score(timestamps, values) -> np.ndarray of scores
    det.flag(timestamps, values)  -> np.ndarray of bools
    det.threshold_scores(scores)  -> flags from already computed scores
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

    def threshold_scores(self, scores: np.ndarray) -> np.ndarray:
        return scores > self.threshold

    def flag(self, timestamps, values) -> np.ndarray:
        return self.threshold_scores(self.score(timestamps, values))


class IsolationForestDetector:
    """Isolation Forest over window features of the residual and the raw signal.

    The forest is fitted per series. `contamination` sets the share of readings
    flagged; the score is the negated sklearn score_samples (higher = stranger).
    """

    name = "iforest"

    def __init__(self, contamination: float = 0.06, method: str = "forecast",
                 n_estimators: int = 200, random_state: int = 0):
        self.contamination = contamination
        self.method = method
        self.n_estimators = n_estimators
        self.random_state = random_state

    def score(self, timestamps, values) -> np.ndarray:
        from sklearn.ensemble import IsolationForest

        from .features import build_features

        X = build_features(values, residuals(timestamps, values, self.method)).to_numpy()
        self.model_ = IsolationForest(n_estimators=self.n_estimators,
                                      contamination=self.contamination,
                                      random_state=self.random_state).fit(X)
        return -self.model_.score_samples(X)

    def threshold_scores(self, scores: np.ndarray) -> np.ndarray:
        return scores > np.quantile(scores, 1 - self.contamination)

    def flag(self, timestamps, values) -> np.ndarray:
        return self.threshold_scores(self.score(timestamps, values))


class EnsembleDetector:
    """Union of a strict residual detector and an Isolation Forest.

    The residual test is precise on sharp deviations; the forest catches slow
    drift and frozen sensors that a point-wise z-score misses. Each score is
    divided by its own cut-off, so the combined score is > 1 exactly when
    either detector fires.
    """

    name = "ensemble"

    def __init__(self, threshold: float = 4.0, contamination: float = 0.05):
        self.residual = ResidualDetector(method="forecast", threshold=threshold)
        self.iforest = IsolationForestDetector(contamination=contamination)

    def score(self, timestamps, values) -> np.ndarray:
        rz = self.residual.score(timestamps, values) / self.residual.threshold
        fs = self.iforest.score(timestamps, values)
        cut = np.quantile(fs, 1 - self.iforest.contamination)
        return np.maximum(rz, fs / cut)

    def threshold_scores(self, scores: np.ndarray) -> np.ndarray:
        return scores > 1.0

    def flag(self, timestamps, values) -> np.ndarray:
        return self.threshold_scores(self.score(timestamps, values))
