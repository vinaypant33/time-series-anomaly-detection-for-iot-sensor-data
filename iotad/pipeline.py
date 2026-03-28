"""Run a detector over every series of a long sensor table."""
from __future__ import annotations

import pandas as pd

from .detectors import EnsembleDetector, IsolationForestDetector, ResidualDetector
from .simulate import iter_series

DETECTORS = {
    "residual": lambda: ResidualDetector(method="forecast"),
    "decompose": lambda: ResidualDetector(method="decompose"),
    "iforest": lambda: IsolationForestDetector(),
    "ensemble": lambda: EnsembleDetector(),
}


def make_detector(name: str):
    try:
        return DETECTORS[name]()
    except KeyError:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None


def detect(df: pd.DataFrame, detector) -> pd.DataFrame:
    """Return the table with `score` and `flag` columns added, series by series."""
    parts = []
    for _, _, g in iter_series(df):
        g = g.copy()
        g["score"] = detector.score(g["timestamp"], g["value"])
        g["flag"] = detector.threshold_scores(g["score"].to_numpy())
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
