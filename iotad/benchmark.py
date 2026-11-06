"""Compare every detector over several simulated datasets."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .evaluate import evaluate
from .pipeline import DETECTORS, detect, make_detector
from .simulate import ANOMALY_KINDS, simulate


def benchmark(seeds=(1, 2, 3, 4, 5), devices: int = 3, days: int = 28) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        df = simulate(n_devices=devices, days=days, seed=seed)
        for name in DETECTORS:
            t0 = time.perf_counter()
            r = evaluate(detect(df, make_detector(name)))
            row = {"detector": name, "seed": seed, "seconds": time.perf_counter() - t0}
            row.update({k: r[k] for k in ("precision", "recall", "f1", "event_recall", "false_alarm_runs")})
            row.update({f"recall_{k}": r["recall_by_kind"].get(k, np.nan) for k in ANOMALY_KINDS})
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(results: pd.DataFrame) -> str:
    mean = results.drop(columns="seed").groupby("detector", sort=False).mean()
    n_seeds = results["seed"].nunique()
    lines = [
        "# Detector benchmark",
        "",
        f"Mean over {n_seeds} simulated datasets (3 devices x 3 sensors x 28 days at 15-minute "
        "resolution each). Regenerate with `python -m iotad benchmark --write`.",
        "",
        "| Detector | Precision | Recall | F1 | Event recall | False-alarm runs | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in mean.iterrows():
        lines.append(f"| {name} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | "
                     f"{r.event_recall:.3f} | {r.false_alarm_runs:.1f} | {r.seconds:.1f} |")
    lines += ["", "Event recall by anomaly kind:", "",
              "| Detector | " + " | ".join(ANOMALY_KINDS) + " |",
              "|---|" + "---|" * len(ANOMALY_KINDS)]
    for name, r in mean.iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{r[f'recall_{k}']:.2f}" for k in ANOMALY_KINDS) + " |")
    return "\n".join(lines) + "\n"
