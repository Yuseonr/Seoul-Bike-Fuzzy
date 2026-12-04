import csv
import io
import json
from datetime import datetime

import pytest

from app import weather


def test_history_counts_pagination_and_csv(client):
    data = client.get("/api/history").json
    assert data["summary"]["total"] == 8760
    assert sum(bucket["n"] for bucket in data["summary"]["by_hour"]) == 8760
    assert sum(bucket["n"] for bucket in data["summary"]["by_month"]) == 8760
    assert data["pages"] == 365
    assert data["rows"][0]["timestamp"] == "2017-12-01T00:00:00+09:00"
    assert client.get("/api/history?page=365").json["rows"][-1]["hour"] == 23

    query = "subset=test&service=open&weather=rain"
    filtered = client.get(f"/api/history?{query}").json
    response = client.get(f"/api/history?{query}&format=csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert 0 < len(rows) == filtered["summary"]["total"] <= 30
    assert all(row["subset"] == "test" and float(row["rainfall"]) > 0 for row in rows)
    assert sum(int(row["actual"]) for row in rows) == filtered["summary"]["rentals"]
    assert client.get("/api/history?start=2018-11-30&end=2017-12-01").status_code == 400


@pytest.mark.parametrize(("day", "subset"), [("2017-12-01", "train"), ("2018-08-15", "validation")])
def test_historical_inference_preserves_dataset_partition(client, day, subset):
    row = client.get(f"/api/observations?scope=all&date={day}").json["observations"][0]
    values = {key: row[key] for key in ("hour", "temperature", "humidity", "rainfall", "operating")}
    values["observation_id"] = row["timestamp"]
    result = client.post("/api/infer", json=values).json
    assert result["historical"]["subset"] == subset
    assert result["historical"]["actual"] == row["actual"]
    assert client.get(f"/api/observations?date={day}").status_code == 404
    assert client.post("/api/infer", json=values | {"rainfall": 99}).json["historical"] is None


def test_comparison_matches_individual_inference_and_respects_service(client):
    a = {"hour": 17, "temperature": 20, "humidity": 65, "rainfall": 0, "operating": True}
    b = a | {"rainfall": 5, "operating": False}
    data = client.post("/api/compare", json={"cases": [a, b]}).json
    result = client.post("/api/infer", json=a).json
    expected = result["aggregation"]["prediction"]
    model_a, model_b = data["cases"]
    assert model_a["prediction"] == pytest.approx(expected)
    assert model_a["profile"][17] == pytest.approx(expected)
    assert len(model_a["profile"]) == 24
    assert model_b["profile"] == [0.0] * 24
    assert model_b["dominant_rule"] is None
    assert data["difference"] == pytest.approx(-expected)
    error = client.post("/api/compare", json={"cases": [a, b | {"humidity": -1}]})
    assert error.status_code == 400
    assert "B.humidity" in error.json["error"]["fields"]


def test_weather_aligns_with_seoul_hour_and_combines_liquid_rain(client, monkeypatch):
    class FrozenDateTime:
        @staticmethod
        def now(zone):
            return datetime(2026, 12, 5, 0, 15, tzinfo=zone)

    hourly = {
        "time": ["2026-12-04T23:00", "2026-12-05T00:00"],
        "temperature_2m": [5, 4.2],
        "relative_humidity_2m": [80, 92],
        "rain": [0, 1.0],
        "showers": [0, 0.4],
    }
    monkeypatch.setattr(weather, "datetime", FrozenDateTime)
    monkeypatch.setattr(
        weather, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"hourly": hourly}).encode())
    )
    result = client.get("/api/weather").json
    assert result["timestamp"] == "2026-12-05T00:00:00+09:00"
    assert result["input"] == {"hour": 0, "temperature": 4.2, "humidity": 92, "rainfall": 1.4}

    hourly["temperature_2m"][1] = None
    response = client.get("/api/weather")
    assert response.status_code == 503
    assert response.json["error"]["code"] == "weather_unavailable"
