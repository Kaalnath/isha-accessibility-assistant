"""Health and status endpoints."""
from flask import Blueprint, current_app, jsonify

from app import __version__

bp = Blueprint("health", __name__, url_prefix="/api")


@bp.get("/health")
def health():
    """Liveness probe. Stays healthy when the sign model is absent (that is a supported state)."""
    state = current_app.extensions["isha"]
    return jsonify(status="ok", app="Isha", version=__version__, model=state["status"].to_dict())


@bp.get("/status")
def status():
    """Everything the frontend needs: model state, supported signs, recording and sampling limits."""
    state = current_app.extensions["isha"]
    cfg = current_app.config
    recognizer = state["recognizer"]
    return jsonify(
        model=state["status"].to_dict(),
        supported_signs=list(recognizer.labels) if recognizer else [],
        limits={
            "max_frames": cfg["MAX_FRAMES"],
            "max_frame_bytes": cfg["MAX_FRAME_BYTES"],
            "frame_interval_seconds": cfg["FRAME_INTERVAL_SECONDS"],
            "min_frame_interval_seconds": cfg["MIN_FRAME_INTERVAL_SECONDS"],
            "max_frame_interval_seconds": cfg["MAX_FRAME_INTERVAL_SECONDS"],
            "sampling_options_seconds": cfg["SAMPLING_OPTIONS_SECONDS"],
            "min_recording_seconds": cfg["MIN_RECORDING_SECONDS"],
            "max_recording_seconds": cfg["MAX_RECORDING_SECONDS"],
            "min_recording_bytes": cfg["MIN_RECORDING_BYTES"],
            "max_recording_bytes": cfg["MAX_RECORDING_BYTES"],
            "allowed_recording_types": ["video/webm", "video/mp4"],
        },
    )
