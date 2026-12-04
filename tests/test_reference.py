import json
from pathlib import Path

import numpy as np
import pytest

from app.model import INPUT_FIELDS


def test_report_example(model):
    result = model.infer(17, 19.3, 49, 0, True)
    assert abs(result["prediction"] - 1892.41) < 0.005
    assert result["weights"].argmax() == 2
    np.testing.assert_allclose(
        result["z"],
        [-1.366025, -0.366025, 0.461536, -0.451639, -0.208789],
        rtol=0,
        atol=0.0000005,
    )
    np.testing.assert_allclose(
        result["gaussian_mu"],
        [
            [0.4903, 0.9774, 0.4191, 0.9542, 0.9974],
            [0.5309, 0.2899, 0.9182, 0.7573, 0.9944],
            [0.7324, 0.9203, 0.9431, 0.9924, 0.9974],
            [0.4728, 0.9704, 0.9524, 0.0100, 0.2346],
            [0.0125, 0.8405, 0.9220, 0.4752, 0.9925],
        ],
        rtol=0,
        atol=0.00005,
    )
    np.testing.assert_allclose(
        result["contributions"],
        [-166.6478, 123.5982, 1928.4959, 1.1064, 5.8585],
        atol=0.0001,
        rtol=0,
    )
    np.testing.assert_allclose(result["consequent"], model.theta @ np.r_[1, result["z"]])


def test_notebook_presets(app, model):
    reference_path = Path(app.config["ARTIFACT_DIR"]) / "reference_cases.json"
    for case in json.loads(reference_path.read_text()):
        prediction = model.infer(**{key: case[key] for key in INPUT_FIELDS})
        for key in (
            "x",
            "z",
            "fcm_u",
            "distance",
            "gaussian_mu",
            "weights",
            "consequent",
            "contributions",
            "prediction",
        ):
            np.testing.assert_allclose(prediction[key], case[key], rtol=1e-9, atol=1e-6)


def test_notebook_predictions_row_by_row(app, model):
    data = app.extensions["bike_data"].evaluation
    rows = data["predictions"]
    inputs = {key: [row[key] for row in rows] for key in INPUT_FIELDS}
    prediction = model.infer_batch(**inputs)["prediction"]
    assert len(prediction) == 1272
    expected = np.array([row["prediction"] for row in rows])
    np.testing.assert_allclose(prediction, expected, rtol=1e-9, atol=1e-6)

    residual = np.array([row["actual"] for row in rows]) - prediction
    assert np.abs(residual).mean() == pytest.approx(data["test"]["MAE"], abs=1e-9)
    assert np.sqrt(np.mean(residual**2)) == pytest.approx(data["test"]["RMSE"], abs=1e-9)
    assert round(data["test"]["MAE"], 2) == 229.65
    assert round(data["test"]["RMSE"], 2) == 337.62
    assert round(data["test"]["R2"], 3) == 0.634
    assert data["segments"]["Jam layanan tutup"] == {"n": 96, "MAE": 0, "RMSE": 0, "R2": None}
    assert data["segments"]["Jam operasional"]["n"] == 1176
    assert round(data["segments"]["Jam operasional"]["MAE"], 2) == 248.39
    print(
        f"Selisih maksimum prediksi notebook dan aplikasi: {np.max(np.abs(prediction - expected)):.3e}"
    )
