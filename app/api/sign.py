"""Sign-recognition API.

* ``POST /api/sign/analyze``   full post-recording pipeline (validated metadata, chronological
                               frames, aggregation, outcome). This is what the UI uses.
* ``POST /api/sign/recognize`` lower-level frame endpoint (kept for compatibility).
* ``POST /api/sign/decode``    label-window decoding without a model.
"""
from __future__ import annotations

import io
import json
import logging

import numpy as np
from flask import Blueprint, current_app, jsonify, request
from PIL import Image, UnidentifiedImageError

from app.inference.decoder import WindowPrediction, decode_windows
from app.inference.model_loader import UNAVAILABLE_MESSAGE
from app.inference.pipeline import (ValidationError, analyze_frames, limits_from_config,
                                    parse_recording_meta, validate_timestamps)
from app.inference.text_builder import build_text

log = logging.getLogger("isha.api.sign")
bp = Blueprint("sign", __name__, url_prefix="/api/sign")

MAX_IMAGE_SIDE = 4096
_MAGIC = {b"\xff\xd8\xff": "JPEG", b"\x89PNG": "PNG"}


def _error(code: str, message: str, http: int = 400, **extra):
    return jsonify(error=code, message=message, **extra), http


@bp.errorhandler(ValidationError)
def _validation_error(exc: ValidationError):
    return _error(exc.code, exc.message, exc.http)


def _decode_frame(data: bytes, index: int) -> np.ndarray:
    """Validate magic bytes and decode to an RGB array. Raises ValidationError on bad input."""
    fmt = next((name for magic, name in _MAGIC.items() if data.startswith(magic)), None)
    if fmt is None:
        raise ValidationError("invalid_frame", f"frame {index} is not a JPEG or PNG image")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format != fmt:
                raise ValidationError("invalid_frame", f"frame {index} content does not match its image header")
            if max(img.size) > MAX_IMAGE_SIDE:
                raise ValidationError("invalid_frame", f"frame {index} is larger than {MAX_IMAGE_SIDE}px on a side")
            return np.asarray(img.convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValidationError("invalid_frame", f"frame {index} could not be decoded: {exc}") from exc


def _read_frames(require_timestamps: bool) -> tuple[list[np.ndarray], list[float]]:
    """Read ``frames`` (+ ``timestamps``) from the multipart request, in upload order."""
    cfg = current_app.config
    files = request.files.getlist("frames")
    if not files:
        raise ValidationError("no_frames", "Send at least one image in the 'frames' field.")
    if len(files) > cfg["MAX_FRAMES"]:
        raise ValidationError("too_many_frames", f"At most {cfg['MAX_FRAMES']} frames are accepted.")

    raw = request.form.get("timestamps")
    if raw is None and require_timestamps:
        raise ValidationError("invalid_timestamps", "'timestamps' (JSON list, one per frame) is required.")
    if raw is None:
        timestamps = [i * cfg["FRAME_INTERVAL_SECONDS"] for i in range(len(files))]
    else:
        try:
            timestamps = [float(t) for t in json.loads(raw)]
            if len(timestamps) != len(files) or any(not np.isfinite(t) or t < 0 for t in timestamps):
                raise ValueError
        except (ValueError, TypeError):
            raise ValidationError("invalid_timestamps",
                                  "'timestamps' must be a JSON list with one non-negative number per frame.") from None

    frames = []
    for i, f in enumerate(files):
        data = f.read(cfg["MAX_FRAME_BYTES"] + 1)
        if len(data) > cfg["MAX_FRAME_BYTES"]:
            raise ValidationError("frame_too_large", f"Frame {i} exceeds {cfg['MAX_FRAME_BYTES']} bytes.", 413)
        frames.append(_decode_frame(data, i))
    return frames, timestamps


def _require_recognizer():
    """Return the recognizer, or raise a 503 that states the real reason. Never fabricates a result."""
    state = current_app.extensions["isha"]
    if state["recognizer"] is None:
        status = state["status"]
        exc = ValidationError("model_unavailable", UNAVAILABLE_MESSAGE, 503)
        exc.detail = status.to_dict()
        raise exc
    return state["recognizer"]


@bp.post("/analyze")
def analyze():
    """Analyze a completed recording.

    Multipart fields: ``frames`` (JPEG/PNG, chronological), ``timestamps`` (JSON list of
    seconds, strictly increasing) and ``recording`` (JSON: duration_seconds, size_bytes,
    mime_type, frame_interval_seconds, optional width/height).
    """
    cfg = current_app.config
    meta = parse_recording_meta(request.form.get("recording"), limits_from_config(cfg))
    frames, timestamps = _read_frames(require_timestamps=True)
    validate_timestamps(timestamps, meta.duration_seconds)

    try:
        recognizer = _require_recognizer()
    except ValidationError as exc:
        return _error(exc.code, exc.message, exc.http, detail=getattr(exc, "detail", None))

    try:
        result = analyze_frames(recognizer, frames, timestamps, meta, cfg["MIN_RUN"])
    except Exception:
        log.exception("Inference failed")
        return _error("inference_failed", "Sign recognition failed unexpectedly.", 500)
    return jsonify(status="ok", **result)


@bp.post("/recognize")
def recognize():
    """Lower-level endpoint: frames + optional timestamps, no recording metadata."""
    frames, timestamps = _read_frames(require_timestamps=False)
    try:
        recognizer = _require_recognizer()
    except ValidationError as exc:
        return _error(exc.code, exc.message, exc.http, detail=getattr(exc, "detail", None))
    try:
        preds = recognizer.recognize_frames(frames, timestamps)
    except Exception:
        log.exception("Inference failed")
        return _error("inference_failed", "Sign recognition failed unexpectedly.", 500)
    tokens = decode_windows(preds, recognizer.min_confidence, current_app.config["MIN_RUN"])
    return jsonify(status="ok", windows=[p.to_dict(recognizer.min_confidence) for p in preds], tokens=tokens,
                   text=build_text(tokens, recognizer.display))


@bp.post("/decode")
def decode():
    """Decode already-recognized window predictions into text (no model needed).

    Body: ``{"windows": [{"label": "stop", "confidence": 0.9}, ...], "min_confidence": 0.6}``.
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("windows"), list):
        return _error("invalid_body", "Send JSON like {\"windows\": [{\"label\": \"stop\", \"confidence\": 0.9}]}.")
    try:
        min_conf = float(body.get("min_confidence", 0.6))
        preds = []
        for i, w in enumerate(body["windows"]):
            label = w.get("label")
            if label is not None and not isinstance(label, str):
                raise ValueError(f"window {i}: label must be a string or null")
            preds.append(WindowPrediction(float(i), float(i), label, float(w.get("confidence", 0.0))))
    except (AttributeError, TypeError, ValueError) as exc:
        return _error("invalid_body", f"Invalid windows: {exc}")
    tokens = decode_windows(preds, min_conf)
    return jsonify(tokens=tokens, text=build_text(tokens))
