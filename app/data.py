"""Load the exported observations and diagnostics at application startup."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .model import RULES


@dataclass(frozen=True)
class DashboardData:
    observations: dict
    dates: dict
    presets: list
    evaluation: dict
    clusters: dict

    @classmethod
    def load(cls, directory: Path) -> "DashboardData":
        table = pd.read_csv(directory / "test_predictions.csv")
        if len(table) != 1272 or table["timestamp"].duplicated().any():
            raise ValueError("Artefak data uji harus memiliki 1.272 timestamp unik.")
        rows = table.to_dict("records")
        dates = {}
        for row in rows:
            dates.setdefault(row["timestamp"][:10], []).append(row)
        cases = json.loads((directory / "reference_cases.json").read_text())
        evaluation = json.loads((directory / "evaluation.json").read_text())
        with np.load(directory / "clusters.npz", allow_pickle=False) as archive:
            indices = archive["sample"]
            membership = archive["U"]
            points = archive["pca_points"]
            centers = archive["pca_centers"]
            if (
                membership.shape != (7289, 5)
                or points.shape != (7289, 2)
                or centers.shape != (5, 2)
                or not all(np.isfinite(a).all() for a in (membership, points, centers))
            ):
                raise ValueError("Dimensi atau nilai diagnostik clustering tidak valid.")
            weather = archive["weather"]
            timestamps = archive["timestamps"]
            dominant = membership.argmax(axis=1)
            clusters = {
                "count": len(membership),
                "groups": [
                    {
                        "rule": name,
                        "dominant_count": int((dominant == i).sum()),
                        "mean_membership": float(membership[:, i].mean()),
                    }
                    for i, name in enumerate(RULES)
                ],
                "centers": centers.tolist(),
                "history": archive["history"].tolist(),
                "explained_variance_ratio": archive["pca_explained_variance_ratio"].tolist(),
                "points": [
                    {
                        "x": float(points[i, 0]),
                        "y": float(points[i, 1]),
                        "timestamp": str(timestamps[i]),
                        "hour": int(weather[i, 0]),
                        "temperature": float(weather[i, 1]),
                        "humidity": float(weather[i, 2]),
                        "rainfall": float(weather[i, 3]),
                        "membership": membership[i].tolist(),
                        "rule": RULES[membership[i].argmax()],
                    }
                    for i in indices
                ],
            }
        return cls(
            {row["timestamp"]: row for row in rows},
            dates,
            [{"label": case["label"], "timestamp": case["timestamp"]} for case in cases],
            dict(evaluation, predictions=rows),
            clusters,
        )
