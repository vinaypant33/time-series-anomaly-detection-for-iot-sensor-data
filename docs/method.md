# Detection method

## Data

`iotad/simulate.py` generates readings every 15 minutes for each device and
sensor (temperature, humidity, vibration). Every series has a daily cycle with a
second harmonic, a weekend offset, a small random trend and Gaussian noise. Six
anomaly events are injected per series, never in the first two days:

| Kind | Length | Shape |
|---|---|---|
| spike | 1-3 readings | +/- 6-10 noise sd |
| level_shift | 3-12 hours | +/- 4-7 noise sd |
| drift | 12-24 hours | linear ramp to 6-10 noise sd |
| stuck | 6-12 hours | the last good reading repeated |

Labels are per reading (`is_anomaly`, `anomaly_kind`).

## Expected value: a Prophet-style model

Prophet is not installed in this environment, so `iotad/forecast.py` fits the
same additive model with numpy: a piecewise-linear trend with eight changepoints
over the first 80% of the history, a 4th-order Fourier series for the daily
cycle and a 3rd-order one for the weekly cycle. Changepoint slopes carry a ridge
penalty so the trend cannot chase short events.

The history being fitted contains the anomalies. A plain least-squares fit bent
towards them and inflated the residual sd by about 40%, so the model is fitted
once, readings more than 3 robust sd out are dropped, and it is fitted again.
The residual sd is then taken from the MAD.

A classical decomposition (`iotad/decompose.py`: centred moving-average trend
plus a median seasonal profile per 15-minute slot) is kept as a baseline.

## Detectors

- **residual**: robust z-score of the residual, `(r - median) / (1.4826 MAD)`,
  flagged above 4. Very few false alarms; misses the start of drifts and most of
  each stuck-sensor episode, because a frozen reading only drifts slowly away
  from the expected curve.
- **iforest**: scikit-learn Isolation Forest fitted per series on six window
  features: residual z, its 8- and 32-reading trailing means, z-score of the
  first difference, log ratio of the trailing 8-reading sd to the series'
  typical sd, and log length of the current run of identical readings. The top
  6% of scores are flagged. All features use only past readings, so the same
  features work on a live stream.
- **ensemble**: flags a reading when the residual z is above 4 *or* the forest
  score is in the top 5%. The combined score is `max(z / 4, forest / cut-off)`,
  so it is above 1 exactly when a reading is flagged.

## Scoring

`iotad/evaluate.py` reports point precision, recall and F1, and event-level
numbers per series: an event is detected if any of its readings is flagged,
delay is the number of readings from event start to the first flag, and a
false-alarm run is a run of flags that touches no labelled event.

Point recall understates what an operator sees: a drift's first readings are
within the noise and no detector should flag them. Event recall and false-alarm
runs are closer to "did we raise the right alerts".
