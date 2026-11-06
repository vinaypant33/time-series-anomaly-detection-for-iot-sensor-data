# Detector benchmark

Mean over 5 simulated datasets (3 devices x 3 sensors x 28 days at 15-minute resolution each). Regenerate with `python -m iotad benchmark --write`.

| Detector | Precision | Recall | F1 | Event recall | False-alarm runs | Seconds |
|---|---|---|---|---|---|---|
| residual | 0.994 | 0.347 | 0.514 | 0.930 | 3.8 | 0.1 |
| decompose | 0.912 | 0.171 | 0.288 | 0.889 | 21.2 | 0.0 |
| iforest | 0.751 | 0.585 | 0.658 | 0.993 | 101.2 | 1.9 |
| ensemble | 0.811 | 0.558 | 0.661 | 0.993 | 59.6 | 1.8 |

Event recall by anomaly kind:

| Detector | spike | level_shift | drift | stuck |
|---|---|---|---|---|
| residual | 0.97 | 0.96 | 1.00 | 0.79 |
| decompose | 0.97 | 0.86 | 0.93 | 0.79 |
| iforest | 1.00 | 0.98 | 0.98 | 1.00 |
| ensemble | 1.00 | 0.97 | 1.00 | 1.00 |
