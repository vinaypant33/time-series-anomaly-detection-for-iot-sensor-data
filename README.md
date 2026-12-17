# Time Series Anomaly Detection for IoT Sensor Data

Flags anomalies in IoT sensor streams (temperature, humidity, vibration) by
comparing each reading with a seasonal forecast and scoring window features with
an Isolation Forest. Results are browsable in a small Flask dashboard.

**My role:** Data Scientist

## What it does

1. **Simulate** sensor data: 15-minute readings per device and sensor with daily
   and weekly cycles, trend and noise, plus labelled anomaly events of four
   kinds: spikes, level shifts, slow drifts and stuck (frozen) sensors.
2. **Forecast** the expected value with a Prophet-style additive model
   (piecewise-linear trend + daily and weekly Fourier terms), fitted robustly so
   the anomalies in the history do not pull the fit.
3. **Score** each reading three ways:
   - `residual`: robust z-score of the forecast residual
   - `iforest`: Isolation Forest over window features (residual z and its
     rolling means, change z-score, rolling volatility, length of flat runs)
   - `ensemble`: either of the two above (default)
4. **Evaluate** against the labels at reading level and event level.
5. **Serve** a dashboard: per-series summary, charts with flagged readings, and
   a JSON API.

Prophet is not installed here, so `iotad/forecast.py` implements the same model
structure with numpy least squares; it does not do Prophet's Bayesian
uncertainty simulation. Details in [`docs/method.md`](docs/method.md).

## Run it

Python 3.9+ with numpy, pandas and scikit-learn; Flask and matplotlib for the
dashboard; pytest for the tests.

```bash
python -m iotad simulate                 # out/sensors.csv  (3 devices x 3 sensors x 28 days)
python -m iotad detect --detector ensemble   # out/flagged.csv  (also: residual, decompose, iforest)
python -m iotad evaluate                 # precision / recall / F1, event recall by kind
python -m iotad benchmark --write        # all detectors over 5 seeds -> docs/results.md
python -m iotad serve                    # dashboard on http://127.0.0.1:5000
python -m pytest -q
```

Dashboard routes: `/`, `/series/<device>/<sensor>`, `/api/anomalies?device=&sensor=`,
`/api/summary`.

## Layout

```
iotad/simulate.py    synthetic sensor data with labelled anomaly events
iotad/decompose.py   classical additive decomposition (baseline)
iotad/forecast.py    Prophet-style Fourier + changepoint forecaster, robust refit
iotad/features.py    trailing window features for the Isolation Forest
iotad/detectors.py   residual, Isolation Forest and ensemble detectors
iotad/pipeline.py    run a detector over every series
iotad/evaluate.py    point and event metrics
iotad/benchmark.py   multi-seed comparison
iotad/dashboard.py   Flask dashboard and JSON API
tests/               pytest suite (15 tests)
docs/                method notes and benchmark results
```

## Results on the synthetic data

Default dataset (seed 42: 24,192 readings, 54 anomaly events), ensemble
detector: precision 0.80, recall 0.62, F1 0.70; all 54 events detected, 70
false-alarm runs over 9 series x 28 days.

Mean over five seeds ([`docs/results.md`](docs/results.md)):

| Detector | Precision | Recall | F1 | Event recall |
|---|---|---|---|---|
| decompose (baseline) | 0.91 | 0.17 | 0.29 | 0.89 |
| residual | 0.99 | 0.35 | 0.51 | 0.93 |
| iforest | 0.75 | 0.59 | 0.66 | 0.99 |
| ensemble | 0.81 | 0.56 | 0.66 | 0.99 |

The residual test almost never raises a false alarm but misses about one in
five stuck-sensor episodes (event recall 0.79 for `stuck`); the Isolation
Forest's flat-run and volatility features catch all of them. The ensemble keeps
the forest's event recall with fewer false alarms (59.6 runs vs 101.2 on
average). Point recall stays well below event recall because the first readings
of a drift sit inside the noise.

Making the forecaster robust (trim and refit) raised the residual detector's F1
on the default dataset from 0.31 to 0.48.

These numbers come from simulated data whose anomalies follow the shapes in
`simulate.py`; real sensors will need the thresholds tuned on labelled incidents.

## Next steps

- Score a live stream: fit the forecaster on a trailing window and score new
  readings incrementally (the features already use only past readings)
- Cross-sensor features (a temperature drift with normal humidity on the same device)
- Merge nearby flags into incidents and alert per incident instead of per reading
- Swap in Prophet itself where it can be installed and compare
