"""Execute the computational cells of the final notebook and export verified artifacts."""

import argparse
import hashlib
import json
import math
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/SeoulBikeData.csv"
OUTPUT = ROOT / "artifacts"
PRESETS = {
    "Kasus laporan": "2018-10-15T17:00:00+09:00",
    "Layanan tutup": "2018-10-09T00:00:00+09:00",
    "Kondisi hujan": "2018-10-10T02:00:00+09:00",
}
COLUMNS = {
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Rainfall(mm)": "rainfall",
    "operasional": "operating",
    "y": "actual",
}


def run_notebook(notebook: Path):
    cells = json.loads(notebook.read_text())["cells"]
    namespace = {
        "np": np,
        "pd": pd,
        "cdist": cdist,
        "softmax": softmax,
        "KMeans": KMeans,
        "StandardScaler": StandardScaler,
        "mean_absolute_error": mean_absolute_error,
        "mean_squared_error": mean_squared_error,
        "r2_score": r2_score,
        "SEED": 2026,
        "DATA_PATH": DATASET,
        "display": lambda _: None,
    }
    for index in (4, 6, 11, 13, 15, 17, 19, 29):
        source = "".join(cells[index]["source"])
        if index == 4:
            source = source[source.index("df = pd.read_csv") :]
        if index == 29:
            source = 'cl = model["cluster"]\nrule_names = ["R1", "R2", "R3", "R4", "R5"]\n' + source
        source = source.split("\nfig, ")[0].split("\nhours = ")[0]
        # Execute only the explicitly supplied trusted notebook; this runs during offline export, never in Flask.
        exec(compile(source, f"{notebook.name}:cell-{index}", "exec"), namespace)  # noqa: S102
    return namespace


def verify(run, validation, test):
    """Check stored notebook outputs before writing any artifacts."""
    for actual, expected, decimals in [
        (tuple(validation.values()), (235.900, 343.472, 0.772), 3),
        (tuple(test.values()), (229.648, 337.620, 0.634), 3),
        (run["x"][0], [-1.366025, -0.366025, 0.461536, -0.451639, -0.208789], 6),
        (run["w"], [0.2050, 0.1142, 0.6748, 0.0011, 0.0049], 4),
        (run["contributions"], [-166.6478, 123.5982, 1928.4959, 1.1064, 5.8585], 4),
    ]:
        np.testing.assert_allclose(actual, expected, atol=0.5 * 10**-decimals, rtol=0)

    cluster, scaler = run["cl"], run["scaler"]
    centers = cluster["centers"] * scaler.scale_ + scaler.mean_
    np.testing.assert_allclose(
        centers[:, 2:4],
        [[2.610, 42.889], [13.806, 63.386], [23.249, 46.802], [16.431, 91.860], [14.301, 71.128]],
        atol=0.0005,
        rtol=0,
    )
    np.testing.assert_allclose(
        [cluster["FPC"], cluster["XB"]], [0.3619, 0.4389], rtol=0, atol=0.00005
    )
    if cluster["iterations"] != 180 or not math.isclose(
        run["prediction_example"], 1892.41, abs_tol=0.005
    ):
        raise ValueError("Reproduksi menyimpang dari output notebook final.")


def save_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def export(notebook: Path):
    with threadpool_limits(limits=1):
        run = run_notebook(notebook)
    df, scaler, cluster = run["df"], run["scaler"], run["cl"]
    validation = run["metrics"](run["yva"], run["pred_val"])
    test = run["metrics"](run["ytest"], run["pred"])
    verify(run, validation, test)

    model = run["model"]
    train_rows = df.loc[run["refit"] & df["operasional"]]
    test_rows = df.loc[run["test"]]
    features = run["features"]
    config = dict(run["params"], tol=3e-5, max_iter=600, epsilon=1e-8, spread_floor=0.25, n_init=5)
    csv_hash = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    notebook_hash = hashlib.sha256(notebook.read_bytes()).hexdigest()
    diagnostics = {
        key: cluster[key].item() if isinstance(cluster[key], np.generic) else cluster[key]
        for key in ("iterations", "converged", "FPC", "XB", "separation")
    }
    model_parameters = {
        "schema_version": 1,
        "model_version": f"seoul-fcm-sugeno-{notebook_hash[:12]}",
        "feature_names": features,
        "rule_names": run["rule_names"],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "centers": cluster["centers"].tolist(),
        "spread": cluster["spread"].tolist(),
        "theta": model["theta"].tolist(),
        "config": config,
        "training_ranges": {
            dst: [float(train_rows[src].min()), float(train_rows[src].max())]
            for src, dst in COLUMNS.items()
            if dst not in {"operating", "actual"}
        },
        "diagnostics": diagnostics,
        "provenance": {
            "dataset_sha256": csv_hash,
            "notebook_sha256": notebook_hash,
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn")
            },
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }

    pca = PCA(n_components=2).fit(run["Xfit"][run["open_fit"]])
    points = pca.transform(run["Xfit"][run["open_fit"]])
    sample = np.random.default_rng(config["seed"]).choice(len(points), 1700, replace=False)

    predictions = test_rows[list(COLUMNS)].rename(columns=COLUMNS).copy()
    predictions.insert(
        0, "timestamp", test_rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    )
    predictions["prediction"] = run["pred"]
    predictions["residual"] = predictions["actual"] - predictions["prediction"]

    weekdays = test_rows["timestamp"].dt.day_of_week
    months = test_rows["timestamp"].dt.month
    segments = {
        "Seluruh test": predictions["hour"] >= 0,
        "Jam operasional": predictions["operating"],
        "Jam layanan tutup": ~predictions["operating"],
        "Hujan > 0 mm": predictions["rainfall"] > 0,
        "Tanpa hujan": predictions["rainfall"] == 0,
        "Senin–Jumat": weekdays < 5,
        "Sabtu–Minggu": weekdays >= 5,
        "Oktober": months == 10,
        "November": months == 11,
    }
    summary = {}
    for name, mask in segments.items():
        selected = predictions.loc[mask]
        values = run["metrics"](selected["actual"], selected["prediction"])
        if selected["actual"].nunique() < 2:
            values["R2"] = None
        summary[name] = {"n": len(selected), **values}
    per_hour = [
        {"hour": int(hour), "n": len(rows), "MAE": rows["residual"].abs().mean()}
        for hour, rows in predictions.groupby("hour")
    ]
    subsets = {
        name: {"n": int(mask.sum()), "operational": int((df["operasional"] & mask).sum())}
        for name, mask in (
            ("train", run["train"]),
            ("validation", run["valid"]),
            ("test", run["test"]),
        )
    }
    references = []
    for label, timestamp in PRESETS.items():
        row = predictions.loc[predictions["timestamp"] == timestamp].iloc[0]
        standardized = scaler.transform(df.loc[[row.name], features])
        u, distance = run["fcm_membership"](standardized, cluster["centers"], config["m"])
        weights = run["firing"](
            standardized, cluster["centers"], cluster["spread"], config["width"]
        )[0]
        delta = (standardized - cluster["centers"]) / (config["width"] * cluster["spread"])
        gaussian = np.exp(-0.5 * delta**2)
        consequent = model["theta"] @ np.r_[1, standardized[0]]
        references.append(
            {
                "label": label,
                **row.to_dict(),
                "x": df.loc[row.name, features].astype(float).tolist(),
                "z": standardized[0].tolist(),
                "fcm_u": u[0].tolist(),
                "distance": distance[0].tolist(),
                "gaussian_mu": gaussian.tolist(),
                "weights": weights.tolist(),
                "consequent": consequent.tolist(),
                "contributions": (weights * consequent).tolist(),
            }
        )

    OUTPUT.mkdir(exist_ok=True)
    save_json("model.json", model_parameters)
    save_json(
        "evaluation.json",
        {
            "validation": validation,
            "test": test,
            "subsets": subsets,
            "segments": summary,
            "mae_by_hour": per_hour,
        },
    )
    save_json("reference_cases.json", references)
    predictions.to_csv(OUTPUT / "test_predictions.csv", index=False)
    np.savez_compressed(
        OUTPUT / "clusters.npz",
        U=cluster["U"],
        history=cluster["history"],
        pca_mean=pca.mean_,
        pca_components=pca.components_,
        pca_points=points,
        pca_centers=pca.transform(cluster["centers"]),
        pca_explained_variance_ratio=pca.explained_variance_ratio_,
        indices=train_rows.index.to_numpy(),
        sample=sample,
        timestamps=train_rows["timestamp"]
        .dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
        .to_numpy(dtype="U25"),
        weather=train_rows[list(COLUMNS)[:4]].to_numpy(dtype=float),
    )
    print(
        f"Ekspor terverifikasi: {len(predictions)} prediksi test, {cluster['iterations']} iterasi FCM."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekspor model dari notebook final yang tepercaya.")
    parser.add_argument(
        "--notebook", type=Path, required=True, help="Lokasi notebook di luar repositori"
    )
    arguments = parser.parse_args()
    if not arguments.notebook.is_file():
        parser.error("File notebook tidak ditemukan.")
    export(arguments.notebook)
