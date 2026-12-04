from datetime import date
from math import isfinite
from pathlib import Path

import numpy as np
from flask import Blueprint, Response, current_app, jsonify, render_template, request, send_file
from plotly import __file__ as plotly_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from .history import SUBSETS, summarize_history
from .model import INPUT_FIELDS, LIMITS, PROFILES, RULES
from .weather import seoul_weather

bp = Blueprint("dashboard", __name__)


def model_data():
    return current_app.extensions["bike_model"], current_app.extensions["bike_data"]


def error(code, message, status=400, fields=None):
    return jsonify(error={"code": code, "message": message, "fields": fields or {}}), status


@bp.errorhandler(RequestEntityTooLarge)
def oversized(_):
    return error("payload_too_large", "Ukuran request melebihi 16 KiB.", 413)


def read_input(fields):
    if not request.is_json:
        return None, error("unsupported_media_type", "Gunakan Content-Type application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return None, error("invalid_input", "JSON tidak dapat dibaca.")
    if not isinstance(payload, dict):
        return None, error("invalid_input", "Kirim sebuah objek JSON.")

    errors = validate_input(payload, fields)
    if "observation_id" in payload and not isinstance(payload["observation_id"], str):
        errors["observation_id"] = "Gunakan timestamp observasi dalam format teks."
    if errors:
        return None, error("invalid_input", "Periksa masukan yang ditandai.", fields=errors)
    return payload, None


def validate_input(payload, fields):
    errors = {}
    for field in fields:
        value = payload.get(field)
        if field == "operating":
            if type(value) is not bool:
                errors[field] = "Gunakan nilai boolean true atau false."
            continue
        low, high = LIMITS[field]
        # Check bounds first so extremely large Python integers never enter isfinite().
        if type(value) not in (int, float) or not low <= value <= high or not isfinite(value):
            errors[field] = f"Gunakan angka antara {low} dan {high}."
        elif field == "hour" and int(value) != value:
            errors[field] = "Jam harus bilangan bulat 0–23."
    return errors


def training_warnings(model, values):
    warnings = []
    for key, (low, high) in model.metadata["training_ranges"].items():
        if key in values and not low <= values[key] <= high:
            name = {"temperature": "Suhu", "humidity": "Kelembapan", "rainfall": "Hujan"}[key]
            warnings.append(f"{name} di luar rentang data latih operasional ({low:g}–{high:g}).")
    return warnings


@bp.get("/")
def simulator():
    model, data = model_data()
    selected = data.presets[0]["timestamp"]
    history = current_app.extensions["bike_history"]
    return render_template(
        "simulator.html",
        presets=data.presets,
        initial=data.observations[selected],
        ranges=model.metadata["training_ranges"],
        limits=LIMITS,
        first_date=history["date"].iloc[0],
        last_date=history["date"].iloc[-1],
    )


@bp.get("/clusters")
def clusters():
    return render_template("clusters.html")


@bp.get("/parameters")
def parameters():
    return render_template("parameters.html")


@bp.get("/evaluation")
def evaluation():
    return render_template("evaluation.html")


@bp.get("/vendor/plotly.min.js")
def plotly():
    return send_file(Path(plotly_file).parent / "package_data" / "plotly.min.js", max_age=86400)


@bp.get("/api/model")
def api_model():
    model, _ = model_data()
    return jsonify(
        **model.metadata,
        profiles=PROFILES,
        input_limits=LIMITS,
        effective_width=model.effective_width.tolist(),
        feature_centers=(model.centers * model.scale + model.mean).tolist(),
        feature_width=(model.effective_width * model.scale).tolist(),
    )


@bp.get("/api/observations")
def api_observations():
    _, data = model_data()
    query = request.args.get("date", "")
    try:
        if date.fromisoformat(query).isoformat() != query:
            raise ValueError
    except ValueError:
        return error(
            "invalid_input",
            "Tanggal harus dalam format YYYY-MM-DD.",
            fields={"date": "Format tidak valid."},
        )
    if request.args.get("scope") == "all":
        history = current_app.extensions["bike_history"]
        rows = history.loc[history["date"] == query]
        if not rows.empty:
            return jsonify(date=query, observations=rows.to_dict("records"))
    if query not in data.dates:
        return error("not_found", "Tanggal berada di luar periode data uji.", 404)
    return jsonify(date=query, observations=data.dates[query])


@bp.post("/api/infer")
def api_infer():
    model, data = model_data()
    payload, invalid = read_input(INPUT_FIELDS)
    if invalid:
        return invalid
    values = {key: payload[key] for key in INPUT_FIELDS}
    values["hour"] = int(values["hour"])
    historical = None
    if "observation_id" in payload:
        row = data.observations.get(payload["observation_id"])
        subset = "test"
        if row is None:
            history = current_app.extensions["bike_history"]
            matched = history.loc[history["timestamp"] == payload["observation_id"]]
            if matched.empty:
                return error("not_found", "Observasi historis tidak ditemukan.", 404)
            row = matched.iloc[0].to_dict()
            subset = row["subset"]
        if all(row[key] == value for key, value in values.items()):
            historical = {"timestamp": row["timestamp"], "actual": row["actual"], "subset": subset}

    result = model.infer(**values)
    final = float(result["prediction"])
    raw = float(result["raw_prediction"])
    clipped = float(result["clipped_prediction"])
    if historical is not None:
        residual = historical["actual"] - final
        historical.update(residual=residual, absolute_error=abs(residual))
    rules = [
        {
            "id": name,
            "weight": float(result["weights"][i]),
            **{key: float(result[key][i]) for key in ("raw_w", "log_w", "consequent")},
            "contribution": float(result["contributions"][i]),
            "underflow": bool(result["raw_w"][i] == 0.0),
        }
        for i, name in enumerate(RULES)
    ]
    return jsonify(
        input=values,
        model_version=model.metadata["model_version"],
        transformation={key: result[key].tolist() for key in ("x", "z")},
        clustering={key: result[key].tolist() for key in ("distance", "fcm_u")},
        fuzzification={
            "gaussian_mu": result["gaussian_mu"].tolist(),
            "effective_width": model.effective_width.tolist(),
            "curves": model.gaussian_curves(values, result["x"]),
        },
        rules=rules,
        aggregation={
            "raw_prediction": raw,
            "clipped_prediction": clipped,
            "prediction": final,
            "operational_override": not values["operating"],
            "nonnegative_clipping": raw < 0,
        },
        historical=historical,
        warnings=training_warnings(model, values),
    )


@bp.get("/api/clusters")
def api_clusters():
    model, data = model_data()
    return jsonify(**data.clusters, diagnostics=model.metadata["diagnostics"])


@bp.get("/api/evaluation")
def api_evaluation():
    _, data = model_data()
    return jsonify(data.evaluation)


@bp.post("/api/scenario")
def api_scenario():
    model, _ = model_data()
    payload, invalid = read_input(("humidity", "rainfall"))
    if invalid:
        return invalid
    hours = np.arange(24)
    temperatures = np.linspace(-5, 33, 44)
    result = model.infer_batch(
        hours.repeat(len(temperatures)),
        np.tile(temperatures, len(hours)),
        payload["humidity"],
        payload["rainfall"],
        True,
    )
    return jsonify(
        hours=hours.tolist(),
        temperatures=temperatures.tolist(),
        prediction=result["prediction"].reshape(len(hours), len(temperatures)).tolist(),
        humidity=payload["humidity"],
        rainfall=payload["rainfall"],
        operating=True,
        warnings=training_warnings(model, {key: payload[key] for key in ("humidity", "rainfall")}),
    )


@bp.get("/data")
def history_page():
    source = current_app.extensions["bike_history"]
    return render_template(
        "history.html",
        start=source["date"].iloc[0],
        end=source["date"].iloc[-1],
        subsets=SUBSETS,
    )


@bp.get("/simulations")
def simulations():
    return render_template("simulations.html", limits=LIMITS)


@bp.get("/api/weather")
def api_weather():
    try:
        result = seoul_weather()
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return error(
            "weather_unavailable",
            "Cuaca Seoul belum bisa dimuat. Coba lagi atau masukkan cuaca secara manual.",
            503,
        )
    return jsonify(result)


@bp.get("/api/history")
def api_history():
    rows = current_app.extensions["bike_history"]
    start = request.args.get("start", rows["date"].iloc[0])
    end = request.args.get("end", rows["date"].iloc[-1])
    subset = request.args.get("subset", "all")
    service = request.args.get("service", "all")
    weather = request.args.get("weather", "all")
    try:
        valid_dates = all(value == date.fromisoformat(value).isoformat() for value in (start, end))
        page = int(request.args.get("page", "1"))
    except ValueError:
        return error("invalid_input", "Tanggal atau halaman tidak valid.")
    if not valid_dates or not rows["date"].iloc[0] <= start <= end <= rows["date"].iloc[-1]:
        return error("invalid_input", "Pilih rentang tanggal dalam periode dataset.")
    if subset not in {"all", *SUBSETS} or service not in {"all", "open", "closed"}:
        return error("invalid_input", "Pilihan bagian data atau status layanan tidak valid.")
    if page < 1 or weather not in {"all", "dry", "rain"}:
        return error("invalid_input", "Pilihan halaman atau cuaca tidak valid.")

    selected = rows.loc[rows["date"].between(start, end)]
    if subset != "all":
        selected = selected.loc[selected["subset"] == subset]
    if service != "all":
        selected = selected.loc[selected["operating"] == (service == "open")]
    if weather != "all":
        selected = selected.loc[(selected["rainfall"] > 0) == (weather == "rain")]
    if request.args.get("format") == "csv":
        return Response(
            selected.to_csv(index=False),
            mimetype="text/csv",
            headers={"Content-Disposition": 'attachment; filename="seoul-bike-observasi.csv"'},
        )
    size = 24
    pages = max(1, (len(selected) + size - 1) // size)
    page = min(page, pages)
    return jsonify(
        summary=summarize_history(selected),
        page=page,
        pages=pages,
        rows=selected.iloc[(page - 1) * size : page * size].to_dict("records"),
    )


@bp.post("/api/compare")
def api_compare():
    model, _ = model_data()
    payload, invalid = read_input(())
    if invalid:
        return invalid
    cases = payload.get("cases")
    if (
        not isinstance(cases, list)
        or len(cases) != 2
        or not all(isinstance(case, dict) for case in cases)
    ):
        return error("invalid_input", "Masukkan dua skenario.")
    errors = {
        f"{'AB'[i]}.{key}": message
        for i, case in enumerate(cases)
        for key, message in validate_input(case, INPUT_FIELDS).items()
    }
    if errors:
        return error("invalid_input", "Periksa masukan skenario A dan B.", fields=errors)
    hours = np.arange(24)
    results = []
    for case in cases:
        values = {key: case[key] for key in INPUT_FIELDS}
        rest = [values[key] for key in INPUT_FIELDS[1:]]
        trace = model.infer_batch(hours, *rest)
        hour = int(values["hour"])
        predictions = trace["prediction"]
        dominant = trace["weights"][hour].argmax()
        results.append(
            {
                "input": values,
                "prediction": float(predictions[hour]),
                "profile": predictions.tolist(),
                "dominant_rule": RULES[dominant] if values["operating"] else None,
                "peak_hour": int(predictions.argmax()) if values["operating"] else None,
                "warnings": training_warnings(model, values),
            }
        )
    return jsonify(
        cases=results,
        hours=hours.tolist(),
        difference=results[1]["prediction"] - results[0]["prediction"],
    )
