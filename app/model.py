"""Read-only numerical inference for the exported FCM–Sugeno model."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

FEATURES = ("jam_sin", "jam_cos", "suhu", "kelembapan", "hujan_log")
RULES = ("R1", "R2", "R3", "R4", "R5")
INPUT_FIELDS = ("hour", "temperature", "humidity", "rainfall", "operating")
LIMITS = {"hour": (0, 23), "temperature": (-100, 100), "humidity": (0, 100), "rainfall": (0, 500)}
PROFILES = (
    "Relatif dingin, lebih kering",
    "Suhu sedang, kelembapan menengah",
    "Relatif hangat, lebih kering",
    "Sangat lembap, pusat log hujan tertinggi",
    "Suhu sedang, relatif lembap",
)


@dataclass(frozen=True)
class Model:
    metadata: dict
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    spread: np.ndarray
    theta: np.ndarray
    effective_width: np.ndarray
    fuzzifier: float

    @classmethod
    def load(cls, path: Path) -> "Model":
        metadata = json.loads(path.read_text())
        if (
            metadata["schema_version"] != 1
            or tuple(metadata["feature_names"]) != FEATURES
            or tuple(metadata["rule_names"]) != RULES
        ):
            raise ValueError("Versi artefak atau urutan fitur dan aturan tidak sesuai.")

        def array(key, shape, positive=False):
            value = np.asarray(metadata[key], dtype=np.float64)
            if (
                value.shape != shape
                or not np.isfinite(value).all()
                or (positive and (value <= 0).any())
            ):
                raise ValueError(f"Parameter {key} tidak valid.")
            value.setflags(write=False)
            return value

        mean = array("scaler_mean", (5,))
        scale = array("scaler_scale", (5,), positive=True)
        centers = array("centers", (5, 5))
        spread = array("spread", (5, 5), positive=True)
        theta = array("theta", (5, 6))
        config = metadata["config"]
        width, fuzzifier = config["width"], config["m"]
        if not np.isfinite([width, fuzzifier]).all() or width <= 0 or fuzzifier <= 1:
            raise ValueError("Pengali Gaussian atau fuzzifier tidak valid.")
        effective_width = width * spread
        if not np.isfinite(effective_width).all() or (effective_width <= 0).any():
            raise ValueError("Lebar Gaussian efektif tidak valid.")
        effective_width.setflags(write=False)
        return cls(metadata, mean, scale, centers, spread, theta, effective_width, fuzzifier)

    def infer_batch(self, hour, temperature, humidity, rainfall, operating) -> dict:
        hour, temperature, humidity, rainfall, operating = np.broadcast_arrays(
            *map(np.atleast_1d, (hour, temperature, humidity, rainfall, operating))
        )
        angle = 2 * np.pi * hour / 24
        x = np.column_stack(
            (np.sin(angle), np.cos(angle), temperature, humidity, np.log1p(rainfall))
        )
        z = (x - self.mean) / self.scale
        distance = np.maximum(cdist(z, self.centers, "sqeuclidean"), 1e-12)
        inverse_distance = distance ** (-1 / (self.fuzzifier - 1))
        fcm_u = inverse_distance / inverse_distance.sum(axis=1, keepdims=True)

        delta = (z[:, None, :] - self.centers) / self.effective_width
        gaussian_log = -0.5 * delta**2
        log_w = gaussian_log.sum(axis=2)
        weights = softmax(log_w, axis=1)
        design = np.column_stack((np.ones(len(z)), z))
        consequent = design @ self.theta.T
        contributions = weights * consequent
        raw = contributions.sum(axis=1)
        clipped = np.maximum(0.0, raw)
        return {
            "x": x,
            "z": z,
            "distance": distance,
            "fcm_u": fcm_u,
            "gaussian_mu": np.exp(gaussian_log),
            "log_w": log_w,
            "raw_w": np.exp(log_w),
            "weights": weights,
            "consequent": consequent,
            "contributions": contributions,
            "raw_prediction": raw,
            "clipped_prediction": clipped,
            "prediction": np.where(operating, clipped, 0.0),
        }

    def infer(
        self, hour: int, temperature: float, humidity: float, rainfall: float, operating: bool
    ):
        result = self.infer_batch(hour, temperature, humidity, rainfall, operating)
        return {key: value[0] for key, value in result.items()}

    def gaussian_curves(self, values: dict, transformed_inputs: np.ndarray) -> list:
        """Evaluate each feature on its display axis, using Gaussian model coordinates."""
        ranges = self.metadata["training_ranges"]
        axes = [(-1, 1), (-1, 1), ranges["temperature"], (0, 100), ranges["rainfall"]]
        labels = ["Sinus jam", "Kosinus jam", "Suhu (°C)", "Kelembapan (%)", "Hujan (mm)"]
        curves = []
        for j, ((low, high), label) in enumerate(zip(axes, labels, strict=True)):
            rainfall = j == 4
            active = values["rainfall"] if rainfall else transformed_inputs[j]
            grid = np.linspace(min(low, active), max(high, active), 241)
            x = np.log1p(grid) if rainfall else grid
            z = (x - self.mean[j]) / self.scale[j]
            delta = (z - self.centers[:, j, None]) / self.effective_width[:, j, None]
            curves.append(
                {
                    "label": label,
                    "active": float(active),
                    "x": grid.tolist(),
                    "mu": np.exp(-0.5 * delta**2).tolist(),
                    "center": (self.centers[:, j] * self.scale[j] + self.mean[j]).tolist(),
                    "width": (self.effective_width[:, j] * self.scale[j]).tolist(),
                }
            )
        return curves
