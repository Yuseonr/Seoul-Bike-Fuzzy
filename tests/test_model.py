from dataclasses import replace

import numpy as np
import pytest


def test_periodic_transform_and_zero_rain(model):
    at_zero = model.infer(0, 10, 50, 0, True)
    at_last = model.infer(23, 10, 50, 0, True)
    np.testing.assert_allclose(at_zero["x"], [0.0, 1.0, 10, 50, 0.0])
    assert np.linalg.norm(at_zero["x"][:2] - at_last["x"][:2]) < 0.27


def test_gaussian_centers_and_one_width(model):
    z = model.centers[0, 2]
    temperature = z * model.scale[2] + model.mean[2]
    exact = model.infer(17, temperature, 49, 0, True)
    nearby = model.infer(
        17, temperature + model.effective_width[0, 2] * model.scale[2], 49, 0, True
    )
    assert exact["gaussian_mu"][0, 2] == pytest.approx(1.0)
    assert nearby["gaussian_mu"][0, 2] == pytest.approx(np.exp(-0.5))


@pytest.mark.parametrize("values", [(0, -17.8, 0, 0), (23, 39.4, 100, 35), (23, 100, 100, 500)])
def test_boundary_inputs(model, values):
    result = model.infer(*values, True)
    for key in ("gaussian_mu", "fcm_u", "weights"):
        assert np.isfinite(result[key]).all()
        assert ((0 <= result[key]) & (result[key] <= 1)).all()
    for key in ("fcm_u", "weights"):
        assert result[key].sum() == pytest.approx(1)
    assert model.infer(*values, False)["prediction"] == 0


def test_zero_distance_and_stable_activation(model):
    sample = (17, 19.3, 49, 0, True)
    z = model.infer(*sample)["z"]
    centers = model.centers.copy()
    centers[0] = z
    result = replace(model, centers=centers).infer(*sample)
    assert result["distance"][0] == 1e-12
    assert result["fcm_u"][0] == pytest.approx(1)

    result = replace(model, effective_width=model.effective_width * 0.005).infer(*sample)
    assert (result["raw_w"] == 0).all()
    assert np.isfinite(result["weights"]).all()
    assert result["weights"].sum() == pytest.approx(1)


def test_negatives_are_only_clipped_after_aggregation(model):
    theta = np.zeros((5, 6))
    theta[:, 0] = [-100, 10, 10, 10, 10]
    modified = replace(model, theta=theta)
    result = modified.infer(17, 19.3, 49, 0, True)
    assert result["contributions"][0] < 0
    assert result["raw_prediction"] < 0
    assert result["clipped_prediction"] == 0
    assert result["prediction"] == 0
