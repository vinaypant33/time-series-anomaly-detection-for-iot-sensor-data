"""Flask dashboard over a flagged sensor table.

    /                               summary per device and sensor, newest alerts
    /series/<device>/<sensor>       chart of one series with flagged readings
    /series/<device>/<sensor>.png   the chart image (matplotlib)
    /api/anomalies?device=&sensor=  flagged readings as JSON
    /api/summary                    per-series counts as JSON
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from flask import Flask, Response, abort, jsonify, render_template_string, request  # noqa: E402

from .evaluate import events  # noqa: E402

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>IoT anomaly dashboard</title>
<style>
 body{font-family:system-ui,sans-serif;margin:2rem;color:#222}
 table{border-collapse:collapse;margin:1rem 0}
 td,th{padding:.3rem .8rem;border-bottom:1px solid #ddd;text-align:right}
 td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
 .hot{color:#b00020;font-weight:600}
 img{max-width:100%;border:1px solid #eee}
</style></head><body>
{% block body %}{% endblock %}
</body></html>"""

INDEX = PAGE.replace("{% block body %}{% endblock %}", """
<h1>IoT sensor anomalies</h1>
<p>{{ n_readings }} readings from {{ n_series }} series; {{ n_flagged }} flagged.</p>
<table><tr><th>Device</th><th>Sensor</th><th>Readings</th><th>Flagged</th><th>Alert runs</th><th>Last alert</th></tr>
{% for r in rows %}<tr>
 <td>{{ r.device }}</td><td><a href="/series/{{ r.device }}/{{ r.sensor }}">{{ r.sensor }}</a></td>
 <td>{{ r.readings }}</td><td class="{{ 'hot' if r.flagged else '' }}">{{ r.flagged }}</td>
 <td>{{ r.runs }}</td><td>{{ r.last_alert }}</td></tr>{% endfor %}
</table>""")

SERIES = PAGE.replace("{% block body %}{% endblock %}", """
<p><a href="/">&larr; all series</a></p>
<h1>{{ device }} / {{ sensor }}</h1>
<img src="/series/{{ device }}/{{ sensor }}.png" alt="{{ sensor }} readings">
<h2>Alert runs</h2>
<table><tr><th>Start</th><th>End</th><th>Readings</th><th>Max score</th></tr>
{% for r in runs %}<tr><td>{{ r.start }}</td><td>{{ r.end }}</td><td>{{ r.n }}</td><td>{{ '%.2f' % r.max_score }}</td></tr>{% endfor %}
</table>""")


def summarize(df: pd.DataFrame) -> list[dict]:
    rows = []
    for (device, sensor), g in df.sort_values("timestamp").groupby(["device", "sensor"]):
        flagged = g[g["flag"]]
        rows.append({
            "device": device, "sensor": sensor, "readings": len(g),
            "flagged": int(len(flagged)), "runs": len(events(g["flag"])),
            "last_alert": str(flagged["timestamp"].max()) if len(flagged) else "",
        })
    return rows


def alert_runs(g: pd.DataFrame) -> list[dict]:
    g = g.sort_values("timestamp").reset_index(drop=True)
    return [{"start": str(g["timestamp"][s]), "end": str(g["timestamp"][e - 1]), "n": int(e - s),
             "max_score": float(g["score"][s:e].max())} for s, e in events(g["flag"])]


def plot_series(g: pd.DataFrame) -> bytes:
    g = g.sort_values("timestamp")
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=100)
    ax.plot(g["timestamp"], g["value"], lw=0.7, color="#4a6fa5", label="reading")
    hit = g[g["flag"]]
    ax.scatter(hit["timestamp"], hit["value"], s=9, color="#d1495b", zorder=3, label="flagged")
    ax.set_ylabel(g["sensor"].iloc[0])
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def create_app(df: pd.DataFrame) -> Flask:
    app = Flask(__name__)
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    def series(device: str, sensor: str) -> pd.DataFrame:
        g = df[(df["device"] == device) & (df["sensor"] == sensor)]
        if g.empty:
            abort(404)
        return g

    @app.get("/")
    def index():
        return render_template_string(INDEX, rows=summarize(df), n_readings=len(df),
                                      n_series=df.groupby(["device", "sensor"]).ngroups,
                                      n_flagged=int(df["flag"].sum()))

    @app.get("/series/<device>/<sensor>")
    def series_page(device, sensor):
        return render_template_string(SERIES, device=device, sensor=sensor,
                                      runs=alert_runs(series(device, sensor)))

    @app.get("/series/<device>/<sensor>.png")
    def series_png(device, sensor):
        return Response(plot_series(series(device, sensor)), mimetype="image/png")

    @app.get("/api/summary")
    def api_summary():
        return jsonify(summarize(df))

    @app.get("/api/anomalies")
    def api_anomalies():
        sel = df[df["flag"]]
        for col in ("device", "sensor"):
            if request.args.get(col):
                sel = sel[sel[col] == request.args[col]]
        out = sel[["timestamp", "device", "sensor", "value", "score"]].copy()
        out["timestamp"] = out["timestamp"].astype(str)
        return jsonify(out.to_dict(orient="records"))

    return app
