from pathlib import Path

from flask import Flask
from flask.json.provider import DefaultJSONProvider

from .data import DashboardData
from .history import load_history
from .model import Model

ROOT = Path(__file__).resolve().parents[1]


class StrictJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        kwargs["allow_nan"] = False
        return super().dumps(obj, **kwargs)


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.json = StrictJSONProvider(app)
    app.config.from_mapping(
        ARTIFACT_DIR=ROOT / "artifacts",
        DATASET=ROOT / "data" / "SeoulBikeData.csv",
        MAX_CONTENT_LENGTH=16 * 1024,
    )
    if config:
        app.config.update(config)

    directory = Path(app.config["ARTIFACT_DIR"])
    try:
        app.extensions["bike_model"] = Model.load(directory / "model.json")
        app.extensions["bike_data"] = DashboardData.load(directory)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            f"Artefak model di {directory} tidak siap. Pulihkan artefak proyek atau lihat petunjuk ekspor di README."
        ) from exc

    try:
        app.extensions["bike_history"] = load_history(Path(app.config["DATASET"]))
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Dataset Seoul tidak dapat dibaca dari {app.config['DATASET']}."
        ) from exc

    from .routes import bp

    app.register_blueprint(bp)
    return app
