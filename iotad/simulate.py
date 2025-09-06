"""Synthetic IoT sensor readings with labelled anomalies.

Each (device, sensor) series is a smooth baseline with a daily and a weekly
cycle, a slow trend and Gaussian noise. A handful of anomaly events are then
injected and labelled so the detectors can be scored:

- spike:       1-3 readings far from the baseline
- level_shift: the series jumps up or down for a few hours
- drift:       a slow ramp away from the baseline (a sensor going out of calibration)
- stuck:       the sensor repeats its last reading (a frozen device)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SENSORS = {
    # base level, daily amplitude, weekend offset, noise sd
    "temperature": dict(base=22.0, daily_amp=3.0, weekend=-1.2, noise=0.35),
    "humidity": dict(base=45.0, daily_amp=-6.0, weekend=2.0, noise=1.0),
    "vibration": dict(base=0.80, daily_amp=0.25, weekend=-0.30, noise=0.05),
}
ANOMALY_KINDS = ("spike", "level_shift", "drift", "stuck")


def _baseline(t_hours: np.ndarray, spec: dict, rng: np.random.Generator) -> np.ndarray:
    day_phase = 2 * np.pi * (t_hours - 9.0) / 24.0
    daily = spec["daily_amp"] * (np.sin(day_phase) + 0.3 * np.sin(2 * day_phase))
    weekday = (t_hours // 24).astype(int) % 7
    weekly = np.where(weekday >= 5, spec["weekend"], 0.0)
    trend = rng.normal(0, spec["noise"]) * t_hours / t_hours.max()
    return spec["base"] + daily + weekly + trend


def _inject(values: np.ndarray, noise: float, n_events: int, steps_per_day: int,
            rng: np.random.Generator):
    """Insert non-overlapping anomaly events. Returns (values, kind per point)."""
    n = len(values)
    kinds = np.full(n, "", dtype=object)
    out = values.copy()
    placed = 0
    attempts = 0
    while placed < n_events and attempts < 200:
        attempts += 1
        kind = ANOMALY_KINDS[rng.integers(len(ANOMALY_KINDS))]
        length = {
            "spike": rng.integers(1, 4),
            "level_shift": rng.integers(steps_per_day // 8, steps_per_day // 2),
            "drift": rng.integers(steps_per_day // 2, steps_per_day),
            "stuck": rng.integers(steps_per_day // 4, steps_per_day // 2),
        }[kind]
        # keep the first two days clean so every detector has a warm-up window
        start = int(rng.integers(2 * steps_per_day, n - length - 1))
        span = slice(max(0, start - 4), start + length + 4)
        if (kinds[span] != "").any():
            continue
        sign = rng.choice([-1.0, 1.0])
        idx = slice(start, start + length)
        if kind == "spike":
            out[idx] += sign * rng.uniform(6, 10) * noise
        elif kind == "level_shift":
            out[idx] += sign * rng.uniform(4, 7) * noise
        elif kind == "drift":
            out[idx] += sign * np.linspace(0, rng.uniform(6, 10) * noise, length)
        else:  # stuck
            out[idx] = out[start - 1]
        kinds[idx] = kind
        placed += 1
    return out, kinds


def simulate(n_devices: int = 3, days: int = 28, freq_minutes: int = 15,
             events_per_series: int = 6, seed: int = 42) -> pd.DataFrame:
    """Return a long table: timestamp, device, sensor, value, is_anomaly, anomaly_kind."""
    rng = np.random.default_rng(seed)
    steps_per_day = 24 * 60 // freq_minutes
    n = days * steps_per_day
    ts = pd.date_range("2025-03-03", periods=n, freq=f"{freq_minutes}min")
    t_hours = np.arange(n) * freq_minutes / 60.0

    frames = []
    for d in range(n_devices):
        device = f"dev-{d + 1:02d}"
        for sensor, spec in SENSORS.items():
            base = _baseline(t_hours, spec, rng)
            clean = base + rng.normal(0, spec["noise"], n)
            values, kinds = _inject(clean, spec["noise"], events_per_series, steps_per_day, rng)
            frames.append(pd.DataFrame({
                "timestamp": ts,
                "device": device,
                "sensor": sensor,
                "value": values.round(4),
                "is_anomaly": kinds != "",
                "anomaly_kind": kinds,
            }))
    return pd.concat(frames, ignore_index=True)


def iter_series(df: pd.DataFrame):
    """Yield (device, sensor, frame sorted by time) for each series in a long table."""
    for (device, sensor), g in df.groupby(["device", "sensor"], sort=True):
        yield device, sensor, g.sort_values("timestamp")
