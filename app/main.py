"""Isha Flask application factory.

Run in production with gunicorn (see app/Dockerfile): ``gunicorn "app.main:create_app()"``.
"""
from __future__ import annotations

import logging
import os

from flask import Flask, jsonify, render_template, request

from app import __version__
from app.api import health, sign
from app.inference.model_loader import ModelStatus, load_recognizer

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
       "media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")


def _env_number(name: str, default: float, low: float, high: float, kind=float):
    """Read a numeric env var, falling back to ``default`` (with a warning) if invalid or out of range."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return kind(default)
    try:
        value = kind(float(raw))
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        logging.getLogger("isha").warning("Ignoring %s=%r (expected %s to %s); using %s", name, raw, low, high, default)
        return kind(default)
    return value


def create_app(test_config: dict | None = None, recognizer=None, status: ModelStatus | None = None) -> Flask:
    """Create the app. ``recognizer``/``status`` may be injected (used by tests)."""
    logging.basicConfig(level=os.environ.get("ISHA_LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = Flask(__name__)
    max_mb = float(os.environ.get("ISHA_MAX_UPLOAD_MB", "25"))
    app.config.update(
        MAX_CONTENT_LENGTH=int(max_mb * 1024 * 1024),
        MAX_FRAMES=_env_number("ISHA_MAX_FRAMES", 240, 1, 1000, int),
        MAX_FRAME_BYTES=2 * 1024 * 1024,
        # Frame sampling: 1 frame per second by default; dense sampling can be tested via env or the UI.
        FRAME_INTERVAL_SECONDS=_env_number("ISHA_FRAME_INTERVAL_SECONDS", 1.0, 0.1, 5.0),
        MIN_FRAME_INTERVAL_SECONDS=0.1,
        MAX_FRAME_INTERVAL_SECONDS=5.0,
        SAMPLING_OPTIONS_SECONDS=[1.0, 0.5, 0.25],
        MIN_RUN=_env_number("ISHA_MIN_RUN", 1, 1, 20, int),
        WINDOW_SIZE=_env_number("ISHA_WINDOW_SIZE", 1, 1, 30, int),
        # Optional override of labels.json "min_confidence"; None = use the value in labels.json.
        MIN_CONFIDENCE=_env_number("ISHA_MIN_CONFIDENCE", 0, 0, 1) or None,
        MIN_RECORDING_SECONDS=0.5,
        MAX_RECORDING_SECONDS=45.0,
        MIN_RECORDING_BYTES=1024,
        MAX_RECORDING_BYTES=200 * 1024 * 1024,
        MODEL_DIR=os.environ.get("ISHA_MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models")),
    )
    if test_config:
        app.config.update(test_config)

    if status is None:
        recognizer, status = load_recognizer(app.config["MODEL_DIR"], window_size=app.config["WINDOW_SIZE"],
                                            min_confidence=app.config["MIN_CONFIDENCE"])
    app.extensions["isha"] = {"recognizer": recognizer, "status": status}

    app.register_blueprint(health.bp)
    app.register_blueprint(sign.bp)

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self), geolocation=()")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    def api_error(code, message, http):
        if request.path.startswith("/api/"):
            return jsonify(error=code, message=message), http
        return message, http

    @app.errorhandler(404)
    def not_found(_e):
        return api_error("not_found", "Not found.", 404)

    @app.errorhandler(405)
    def bad_method(_e):
        return api_error("method_not_allowed", "Method not allowed.", 405)

    @app.errorhandler(413)
    def too_large(_e):
        return api_error("payload_too_large", "Upload is too large.", 413)

    @app.errorhandler(500)
    def server_error(_e):
        return api_error("server_error", "Unexpected server error.", 500)

    return app
