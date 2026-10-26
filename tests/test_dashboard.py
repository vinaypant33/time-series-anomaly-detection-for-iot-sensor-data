import pytest

from iotad.pipeline import detect, make_detector
from iotad.simulate import simulate


@pytest.fixture(scope="module")
def client():
    from iotad.dashboard import create_app

    df = detect(simulate(n_devices=1, days=7, seed=5), make_detector("ensemble"))
    app = create_app(df)
    app.config["TESTING"] = True
    return app.test_client()


def test_index_lists_every_series(client):
    html = client.get("/").get_data(as_text=True)
    for sensor in ("temperature", "humidity", "vibration"):
        assert f"/series/dev-01/{sensor}" in html


def test_series_page_and_chart(client):
    assert client.get("/series/dev-01/temperature").status_code == 200
    png = client.get("/series/dev-01/temperature.png")
    assert png.status_code == 200 and png.mimetype == "image/png"
    assert png.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_unknown_series_is_404(client):
    assert client.get("/series/dev-99/temperature").status_code == 404


def test_api_filters_by_sensor(client):
    rows = client.get("/api/anomalies?sensor=humidity").get_json()
    assert rows and {r["sensor"] for r in rows} == {"humidity"}
    summary = client.get("/api/summary").get_json()
    assert sum(r["flagged"] for r in summary) >= len(rows)
