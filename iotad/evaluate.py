"""Point-level and event-level scores for anomaly flags against the labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def point_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def events(labels) -> list[tuple[int, int]]:
    """Contiguous runs of True as (start, end_exclusive) index pairs."""
    labels = np.asarray(labels, dtype=bool).astype(int)
    edges = np.diff(np.concatenate([[0], labels, [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def event_metrics(y_true, y_pred) -> dict:
    """An event counts as detected if any of its points is flagged.

    Also reports the mean delay (in readings) from event start to first flag,
    and the number of flagged runs that do not touch any labelled event.
    """
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    true_events = events(y_true)
    detected, delays = 0, []
    for start, end in true_events:
        hits = np.flatnonzero(y_pred[start:end])
        if len(hits):
            detected += 1
            delays.append(int(hits[0]))
    false_alarms = sum(1 for s, e in events(y_pred) if not y_true[s:e].any())
    return {
        "events": len(true_events),
        "detected": detected,
        "event_recall": detected / len(true_events) if true_events else 0.0,
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "false_alarm_runs": false_alarms,
    }


def evaluate(df: pd.DataFrame, flag_col: str = "flag") -> dict:
    """Score a long table with is_anomaly labels and a boolean flag column."""
    pm = point_metrics(df["is_anomaly"], df[flag_col])
    ev = {"events": 0, "detected": 0, "false_alarm_runs": 0}
    by_kind: dict[str, list[int]] = {}
    for _, g in df.sort_values("timestamp").groupby(["device", "sensor"]):
        em = event_metrics(g["is_anomaly"], g[flag_col])
        for k in ev:
            ev[k] += em[k]
        kinds = g["anomaly_kind"].to_numpy()
        flags = g[flag_col].to_numpy(dtype=bool)
        for s, e in events(g["is_anomaly"]):
            by_kind.setdefault(kinds[s], []).append(int(flags[s:e].any()))
    ev["event_recall"] = ev["detected"] / ev["events"] if ev["events"] else 0.0
    pm.update(ev)
    pm["recall_by_kind"] = {k: float(np.mean(v)) for k, v in sorted(by_kind.items())}
    return pm
