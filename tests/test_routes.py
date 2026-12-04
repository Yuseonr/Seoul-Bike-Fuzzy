import json

import numpy as np
import pytest

SAMPLE = {
    "hour": 17,
    "temperature": 19.3,
    "humidity": 49,
    "rainfall": 0,
    "operating": True,
    "observation_id": "2018-10-15T17:00:00+09:00",
}


def test_all_pages_and_static_assets(client):
    for path in (
        "/",
        "/clusters",
        "/parameters",
        "/evaluation",
        "/vendor/plotly.min.js",
        "/static/vendor/katex/katex.min.js",
        "/static/vendor/katex/fonts/KaTeX_Main-Regular.woff2",
    ):
        assert client.get(path).status_code == 200


def test_inference_trace_and_linked_observation(client):
    response = client.post("/api/infer", json=SAMPLE)
    assert response.status_code == 200
    data = response.json
    assert data["aggregation"]["prediction"] == pytest.approx(1892.4113, abs=0.0001)
    assert data["historical"]["actual"] == 1773
    assert data["historical"]["residual"] < 0
    assert data["historical"]["absolute_error"] == pytest.approx(119.4113, abs=0.0001)
    assert max(data["rules"], key=lambda rule: rule["weight"])["id"] == "R3"
    assert len(data["fuzzification"]["gaussian_mu"]) == 5

    payload = SAMPLE | {"operating": False, "humidity": 100}
    data = client.post("/api/infer", json=payload).json
    assert data["historical"] is None
    assert data["warnings"]
    assert data["aggregation"]["operational_override"]
    assert data["aggregation"]["prediction"] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hour", 24),
        ("hour", 0.5),
        ("hour", True),
        ("temperature", "19.3"),
        ("temperature", None),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("humidity", -1),
        ("humidity", 101),
        ("rainfall", -0.1),
        ("rainfall", 501),
        ("operating", 1),
        ("operating", "true"),
        ("observation_id", False),
    ],
)
def test_invalid_inputs(client, field, value):
    payload = json.dumps(SAMPLE | {field: value})
    response = client.post("/api/infer", data=payload, content_type="application/json")
    assert response.status_code == 400
    assert field in response.json["error"]["fields"]


def test_http_errors(client):
    assert client.post("/api/infer", data="text").status_code == 415
    assert client.post("/api/infer", data="{", content_type="application/json").status_code == 400
    assert client.post("/api/infer", json=[]).status_code == 400
    response = client.post("/api/infer", json=SAMPLE | {"extra": "x" * 16384})
    assert response.status_code == 413
    assert response.json["error"]["code"] == "payload_too_large"
    assert client.get("/api/observations?date=2018-02-30").status_code == 400
    assert client.get("/api/observations?date=2018-10-08").status_code == 404
    assert client.post("/api/infer", json=SAMPLE | {"observation_id": "missing"}).status_code == 404


def test_diagnostic_endpoints(client):
    model = client.get("/api/model").json
    assert model["config"]["width"] == 1.2
    data = client.get("/api/clusters").json
    assert len(data["points"]) == 1700
    assert len(data["history"]) == 180
    assert data["count"] == 7289
    np.testing.assert_allclose(np.sum([point["membership"] for point in data["points"]], axis=1), 1)
    assert len(client.get("/api/evaluation").json["predictions"]) == 1272
    rows = client.get("/api/observations?date=2018-10-15").json["observations"]
    assert len(rows) == 24
    assert rows[17]["timestamp"] == SAMPLE["observation_id"]


def test_scenario_uses_fixed_grid_and_model(client):
    response = client.post("/api/scenario", json={"humidity": 60, "rainfall": 0})
    assert response.status_code == 200
    grid = response.json
    prediction = np.asarray(grid["prediction"])
    assert prediction.shape == (24, 44)
    temperature = grid["temperatures"][22]
    exact = client.post(
        "/api/infer",
        json={
            "hour": 17,
            "temperature": temperature,
            "humidity": 60,
            "rainfall": 0,
            "operating": True,
        },
    ).json
    assert prediction[17, 22] == pytest.approx(exact["aggregation"]["prediction"])
    assert client.post("/api/scenario", json={"humidity": 60, "rainfall": False}).status_code == 400
