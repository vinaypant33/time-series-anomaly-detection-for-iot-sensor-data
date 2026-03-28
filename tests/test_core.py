import numpy as np
import pandas as pd
import pytest

from iotad.decompose import decompose
from iotad.detectors import IsolationForestDetector, ResidualDetector, robust_z
from iotad.evaluate import event_metrics, events, point_metrics
from iotad.features import FEATURES, build_features
from iotad.forecast import FourierForecaster
from iotad.simulate import ANOMALY_KINDS, simulate


@pytest.fixture(scope="module")
def df():
    return simulate(n_devices=1, days=14, seed=3)


def _clean_series(days=14, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-06", periods=days * 96, freq="15min")
    t = np.arange(len(ts)) / 96
    y = 10 + 2 * np.sin(2 * np.pi * t) + rng.normal(0, noise, len(ts))
    return ts, y


def test_simulate_shape_and_labels(df):
    assert len(df) == 14 * 96 * 3
    assert set(df["anomaly_kind"].unique()) <= set(ANOMALY_KINDS) | {""}
    assert (df["is_anomaly"] == (df["anomaly_kind"] != "")).all()
    assert 0.01 < df["is_anomaly"].mean() < 0.2


def test_simulate_is_deterministic():
    a = simulate(n_devices=1, days=5, seed=11)
    b = simulate(n_devices=1, days=5, seed=11)
    pd.testing.assert_frame_equal(a, b)


def test_decompose_recovers_daily_cycle():
    _, y = _clean_series()
    d = decompose(y, 96)
    np.testing.assert_allclose(d.observed, d.trend + d.seasonal + d.resid)
    assert abs(d.seasonal.max() - 2) < 0.3
    assert np.std(d.resid) < 0.3


def test_decompose_needs_two_periods():
    with pytest.raises(ValueError):
        decompose(np.ones(100), 96)


def test_forecaster_fits_seasonal_signal():
    ts, y = _clean_series()
    pred = FourierForecaster().fit(ts, y).predict(ts)
    assert np.std(y - pred["yhat"]) < 0.25
    assert (pred["yhat_lower"] < pred["yhat"]).all() and (pred["yhat"] < pred["yhat_upper"]).all()


def test_robust_z_ignores_outliers():
    x = np.r_[np.zeros(99) + np.linspace(-1, 1, 99), 1000.0]
    z = robust_z(x)
    assert z[-1] > 100 and np.abs(z[:-1]).max() < 3


def test_residual_detector_finds_spike():
    ts, y = _clean_series()
    y[700] += 3.0
    flags = ResidualDetector(threshold=5).flag(ts, y)
    assert flags[700] and flags.sum() <= 3


def test_features_have_no_nans_and_flag_stuck_sensor():
    ts, y = _clean_series()
    y[500:540] = y[499]
    X = build_features(y, y - y.mean())
    assert list(X.columns) == FEATURES and not X.isna().any().any()
    assert X["flat_run"].iloc[539] > X["flat_run"].iloc[400]


def test_iforest_flags_contamination_share():
    ts, y = _clean_series()
    det = IsolationForestDetector(contamination=0.05)
    flags = det.flag(ts, y)
    assert abs(flags.mean() - 0.05) < 0.01


def test_point_and_event_metrics():
    y_true = np.array([0, 1, 1, 0, 0, 1, 0, 0], bool)
    y_pred = np.array([0, 0, 1, 0, 1, 0, 0, 0], bool)
    pm = point_metrics(y_true, y_pred)
    assert (pm["tp"], pm["fp"], pm["fn"]) == (1, 1, 2)
    assert events(y_true) == [(1, 3), (5, 6)]
    em = event_metrics(y_true, y_pred)
    assert em["detected"] == 1 and em["false_alarm_runs"] == 1 and em["mean_delay"] == 1


def test_ensemble_fires_when_either_detector_fires():
    from iotad.detectors import EnsembleDetector

    ts, y = _clean_series()
    y[300] += 4.0          # spike: residual detector
    y[900:960] = y[899]    # frozen sensor: isolation forest
    det = EnsembleDetector()
    flags = det.flag(ts, y)
    assert flags[300]
    assert flags[900:960].any()
