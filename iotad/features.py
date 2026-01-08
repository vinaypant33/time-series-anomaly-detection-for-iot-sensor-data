"""Window features for the Isolation Forest.

A single reading rarely says much on its own; these features describe the
neighbourhood of each reading so that slow problems (drift, level shifts) and
frozen sensors stand out, not only spikes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import robust_z

FEATURES = ["resid_z", "resid_mean_short", "resid_mean_long", "diff_z",
            "log_roll_std", "flat_run"]


def build_features(values, resid, short: int = 8, long: int = 32) -> pd.DataFrame:
    """Features per reading, using only the current and past readings."""
    values = pd.Series(np.asarray(values, dtype=float))
    z = pd.Series(robust_z(resid))
    diff = values.diff().fillna(0.0)
    roll_std = values.rolling(short, min_periods=2).std().bfill()
    typical_std = float(np.median(roll_std)) or 1.0

    # length of the current run of (near) identical readings
    same = (diff.abs() < 1e-9).astype(int)
    flat_run = same.groupby((same == 0).cumsum()).cumsum()

    return pd.DataFrame({
        "resid_z": z,
        "resid_mean_short": z.rolling(short, min_periods=1).mean(),
        "resid_mean_long": z.rolling(long, min_periods=1).mean(),
        "diff_z": pd.Series(robust_z(diff)),
        "log_roll_std": np.log((roll_std + 1e-6) / typical_std),
        "flat_run": np.log1p(flat_run),
    })[FEATURES]
