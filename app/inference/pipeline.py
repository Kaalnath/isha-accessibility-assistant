"""Post-recording analysis pipeline: validation, sampling plan, aggregation, outcome.

The browser records a clip, then (after Stop) samples frames at a configurable
interval and uploads them with timestamps plus metadata about the recording. This
module validates all of that and turns recognizer output into one structured result.
It never invents predictions: with no model it is never reached (the API answers 503).
"""
from __future__ import annotations

import json
import math
import statistics
from decimal import ROUND_HALF_UP, Decimal
from dataclasses import dataclass, field

from .decoder import (STATUS_ACCEPTED, STATUS_LOW_CONFIDENCE, STATUS_UNREADABLE, FramePrediction,
                      WindowPrediction, aggregate_predictions, build_raw_runs, frame_predictions_from_windows)
from .text_builder import build_text

SCOPE_NOTE = ("Isha recognizes isolated signs from a fixed list. It does not translate sentences, "
              "sign-language grammar or signs outside that list.")
OUTCOME_MESSAGES = {
    "recognized": "Recognized {n} sign(s).",
    "recognized_partial": "Recognized {n} sign(s), but parts of the recording were not recognized.",
    "low_confidence": ("Nothing matched a supported sign with enough confidence. "
                       "The sign may be unsupported, unclear, or too quick for the current frame sampling."),
    "no_hands_detected": "No hands were detected in the recording. Keep your hands clearly in view and well lit.",
    "invalid_frames": "None of the sampled frames could be read as an image, so nothing was recognized.",
}


class ValidationError(Exception):
    """A request problem the client can fix. Carries an API error code and HTTP status."""

    def __init__(self, code: str, message: str, http: int = 400):
        super().__init__(message)
        self.code, self.message, self.http = code, message, http


@dataclass(frozen=True)
class AnalysisLimits:
    min_seconds: float = 0.5
    max_seconds: float = 45.0
    min_bytes: int = 1024
    max_bytes: int = 200 * 1024 * 1024
    min_interval: float = 0.1
    max_interval: float = 5.0
    max_frames: int = 240
    allowed_mime: tuple = ("video/webm", "video/mp4")


@dataclass(frozen=True)
class RecordingMeta:
    duration_seconds: float
    size_bytes: int
    mime_type: str
    frame_interval_seconds: float
    width: int = 0
    height: int = 0


def limits_from_config(cfg) -> AnalysisLimits:
    return AnalysisLimits(
        min_seconds=cfg["MIN_RECORDING_SECONDS"], max_seconds=cfg["MAX_RECORDING_SECONDS"],
        min_bytes=cfg["MIN_RECORDING_BYTES"], max_bytes=cfg["MAX_RECORDING_BYTES"],
        min_interval=cfg["MIN_FRAME_INTERVAL_SECONDS"], max_interval=cfg["MAX_FRAME_INTERVAL_SECONDS"],
        max_frames=cfg["MAX_FRAMES"])


def _num(body: dict, key: str, kind=float):
    value = body.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError("invalid_recording_metadata", f"Recording metadata field '{key}' must be a finite number.")
    return kind(value)


def parse_recording_meta(raw: str | None, limits: AnalysisLimits) -> RecordingMeta:
    """Validate the ``recording`` JSON sent with an upload. Raises :class:`ValidationError`."""
    if not raw:
        raise ValidationError("invalid_recording_metadata", "Send 'recording' metadata (duration, size, format, frame interval).")
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        raise ValidationError("invalid_recording_metadata", "'recording' must be valid JSON.") from None
    if not isinstance(body, dict):
        raise ValidationError("invalid_recording_metadata", "'recording' must be a JSON object.")

    duration = _num(body, "duration_seconds")
    size = _num(body, "size_bytes", int)
    interval = _num(body, "frame_interval_seconds")
    mime = body.get("mime_type")
    if not isinstance(mime, str) or not mime:
        raise ValidationError("invalid_recording_metadata", "Recording metadata field 'mime_type' is required.")

    if size <= 0:
        raise ValidationError("recording_empty", "The recording is empty.")
    if size < limits.min_bytes:
        raise ValidationError("recording_empty", "The recording is too small to contain video.")
    if size > limits.max_bytes:
        raise ValidationError("recording_too_large", f"The recording exceeds {limits.max_bytes // (1024 * 1024)} MB.", 413)
    if duration < limits.min_seconds:
        raise ValidationError("recording_too_short", f"The recording is shorter than {limits.min_seconds:g} seconds.")
    if duration > limits.max_seconds:
        raise ValidationError("recording_too_long", f"The recording is longer than {limits.max_seconds:g} seconds.")
    base_mime = mime.split(";")[0].strip().lower()
    if base_mime not in limits.allowed_mime:
        raise ValidationError("unsupported_recording_format",
                              f"Recording format '{base_mime}' is not supported. Use one of: {', '.join(limits.allowed_mime)}.")
    if not limits.min_interval <= interval <= limits.max_interval:
        raise ValidationError("invalid_frame_interval",
                              f"Frame interval must be between {limits.min_interval:g} and {limits.max_interval:g} seconds.")
    return RecordingMeta(duration, size, base_mime, interval, int(body.get("width") or 0), int(body.get("height") or 0))


def validate_timestamps(timestamps: list[float], duration: float, tolerance: float = 0.5) -> None:
    """Require frames in strict chronological order, inside the recording's duration."""
    for i, t in enumerate(timestamps):
        if t < 0 or t > duration + tolerance:
            raise ValidationError("timestamp_out_of_range",
                                  f"Frame {i} timestamp {t:g}s is outside the recording (0 to {duration:g}s).")
        if i and t <= timestamps[i - 1]:
            raise ValidationError("timestamps_not_chronological",
                                  f"Frame {i} (t={t:g}s) is not later than frame {i - 1} (t={timestamps[i - 1]:g}s). "
                                  "Frames must be in chronological order.")


def _round3(x: float) -> float:
    """Round to 3 decimals, ties up on the exact binary value, like JavaScript's Number.toFixed(3).

    (Python's round() is half-to-even, which would put an exact tie like 28.0625 one millisecond
    away from the browser's plan.)"""
    return float(Decimal(x).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class SamplingPlan:
    times: list = field(default_factory=list)
    interval_seconds: float = 0.0
    adjusted: bool = False       # True when the interval had to be widened to respect max_frames


def plan_sample_times(duration: float, interval: float, max_frames: int) -> SamplingPlan:
    """Timestamps (seconds) at which to sample frames. Mirrors ``planSampling`` in frames.js.

    Starts at 0 and steps by ``interval`` while ``t < duration - 0.05``. If that would exceed
    ``max_frames`` the samples are spread evenly over the whole clip (never silently truncated)
    and ``adjusted`` is set. Very short clips yield a single mid-clip sample.
    """
    if interval <= 0 or max_frames < 1:
        raise ValueError("interval must be > 0 and max_frames >= 1")
    if not duration > 0:
        return SamplingPlan([0.0], interval, False)
    count = max(1, math.ceil((duration - 0.05) / interval))
    if duration - 0.05 <= 0:
        return SamplingPlan([_round3(duration / 2)], interval, False)
    if count > max_frames:
        step = duration / max_frames
        return SamplingPlan([_round3(i * step) for i in range(max_frames)], step, True)
    return SamplingPlan([_round3(i * interval) for i in range(count)], interval, False)


def classify_outcome(predictions: list[WindowPrediction], n_segments: int) -> str:
    if n_segments:
        return "recognized"
    if any(p.reason == "low_confidence" for p in predictions):
        return "low_confidence"
    if any(p.reason == "invalid_frame" for p in predictions):
        return "invalid_frames"
    return "no_hands_detected"          # legacy landmark recognizers only; the image model never reports it


def analyze_frames(recognizer, frames, timestamps, meta: RecordingMeta, min_run: int = 1) -> dict:
    """Run the recognizer over chronologically ordered frames and aggregate the result."""
    if hasattr(recognizer, "recognize_with_frames"):
        queue, preds = recognizer.recognize_with_frames(frames, timestamps)     # one inference pass
    else:                                                                         # window-only recognizers
        preds = recognizer.recognize_frames(frames, timestamps)
        queue = (frame_predictions_from_windows(preds, timestamps, recognizer.min_confidence)
                 if len(preds) == len(frames) else [])
    segments = aggregate_predictions(preds, recognizer.min_confidence, min_run)
    tokens = [s.label for s in segments]
    outcome = classify_outcome(preds, len(segments))
    accepted = [p for p in preds if p.label is not None and p.confidence >= recognizer.min_confidence]
    rejected = len(preds) - len(accepted)
    partial = outcome == "recognized" and rejected > 0
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    message_key = "recognized_partial" if partial else outcome
    return {
        "outcome": outcome,
        "partial": partial,
        "message": OUTCOME_MESSAGES[message_key].format(n=len(tokens)),
        "text": build_text(tokens, recognizer.display) if tokens else "",
        "tokens": tokens,
        "segments": [s.to_dict() for s in segments],
        # Every window, accepted or not, with the model's top guess and an explicit ``accepted`` flag.
        # ``label`` is non-null only for accepted windows; ``top_label``/``top_k`` are diagnostics.
        "windows": [p.to_dict(recognizer.min_confidence) for p in preds],
        # RAW DIAGNOSTIC QUEUE: exactly one record per analyzed frame, in chronological order, each with
        # the model's own top-3 even when it was rejected. Not a translation, and kept apart from
        # ``tokens``/``text``/``segments`` (the accepted sign sequence): only ``accepted_label`` is
        # ever non-null for a frame that passed the confidence gate.
        "frame_predictions": [f.to_dict() for f in queue],
        # Consecutive frames with the same (status, top prediction), for retrieval-based correction later.
        "raw_runs": build_raw_runs(queue),
        "summary": {
            "frames_accepted": sum(f.status == STATUS_ACCEPTED for f in queue),
            "frames_low_confidence": sum(f.status == STATUS_LOW_CONFIDENCE for f in queue),
            "frames_unreadable": sum(f.status == STATUS_UNREADABLE for f in queue),
            "frames_analyzed": len(frames),
            "windows": len(preds),
            "windows_recognized": len(accepted),
            "windows_rejected": rejected,
            "windows_low_confidence": sum(p.reason == "low_confidence" for p in preds),
            "windows_no_hand": sum(p.reason == "no_hand_detected" for p in preds),
            "windows_invalid_frame": sum(p.reason == "invalid_frame" for p in preds),
            "recording_seconds": meta.duration_seconds,
            "requested_frame_interval_seconds": meta.frame_interval_seconds,
            "median_frame_gap_seconds": round(statistics.median(gaps), 4) if gaps else None,
            "window_size_frames": getattr(recognizer, "window_size", None),
            "min_confidence": recognizer.min_confidence,
            "mean_confidence_recognized": round(statistics.mean(p.confidence for p in accepted), 4) if accepted else None,
            # Highest confidence among windows the model scored but the gate rejected (None if there were none).
            "max_confidence_rejected": max((p.confidence for p in preds if p.reason == "low_confidence"), default=None),
        },
        "scope": {"mode": "isolated_signs", "supported_signs": list(recognizer.labels), "note": SCOPE_NOTE},
    }
