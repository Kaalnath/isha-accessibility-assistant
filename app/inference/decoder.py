"""Turn per-window predictions into recognized sign segments and label sequences."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class WindowPrediction:
    """Prediction for one temporal window.

    ``label`` is ``None`` whenever the window was *not* recognized (no hand
    detected, or confidence below the threshold). ``reason`` says why.

    Diagnostics only: ``top_label`` / ``top_k`` carry the model's best guesses even when the window
    was rejected. They are NOT recognitions. Only ``label`` (never ``top_label``) feeds
    aggregation, text and speech, so a rejected window can never become output text.
    ``top_k`` is a tuple of ``(label, confidence)`` pairs, best first; empty when no prediction
    was made (e.g. an unreadable frame).
    """
    start: float
    end: float
    label: str | None
    confidence: float
    reason: str | None = None
    top_label: str | None = None
    top_k: tuple = ()

    def to_dict(self, min_confidence: float | None = None) -> dict:
        """JSON-ready dict. With ``min_confidence`` it also states whether the window was accepted."""
        d = asdict(self)
        d["top_k"] = [{"label": lab, "confidence": conf} for lab, conf in self.top_k]
        if min_confidence is not None:
            d["accepted"] = self.label is not None and self.confidence >= min_confidence
        return d


@dataclass(frozen=True)
class Segment:
    """A run of consecutive accepted windows that agree on one label."""
    label: str
    start: float
    end: float
    windows: int
    mean_confidence: float
    max_confidence: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean_confidence"] = round(d["mean_confidence"], 4)
        d["max_confidence"] = round(d["max_confidence"], 4)
        return d


def aggregate_predictions(predictions: list[WindowPrediction], min_confidence: float = 0.6,
                          min_run: int = 1) -> list[Segment]:
    """Aggregate window predictions across a whole recording, in chronological order.

    * A window is accepted only if it has a label and ``confidence >= min_confidence``.
    * Consecutive accepted windows with the same label form one segment (one sign held
      across several windows is reported once).
    * A rejected window ends the current segment, so the same sign performed twice with
      a gap in between yields two segments.
    * Segments shorter than ``min_run`` windows are dropped as unstable.

    The input order is trusted to be chronological; callers validate timestamps first.
    """
    segments: list[Segment] = []
    run: list[WindowPrediction] = []

    def flush() -> None:
        nonlocal run
        if run and len(run) >= min_run:
            confs = [w.confidence for w in run]
            segments.append(Segment(run[0].label, run[0].start, run[-1].end, len(run),
                                    sum(confs) / len(confs), max(confs)))
        run = []

    for p in predictions:
        accepted = p.label is not None and p.confidence >= min_confidence
        if not accepted:
            flush()
        elif run and p.label == run[-1].label:
            run.append(p)
        else:
            flush()
            run = [p]
    flush()
    return segments


def decode_windows(predictions: list[WindowPrediction], min_confidence: float = 0.6,
                   min_run: int = 1) -> list[str]:
    """Label sequence for ``predictions`` (see :func:`aggregate_predictions`)."""
    return [s.label for s in aggregate_predictions(predictions, min_confidence, min_run)]


# ---------------------------------------------------------------------------------------------
# Raw frame-prediction queue
#
# One record per sampled frame, in chronological order. This is DIAGNOSTIC EVIDENCE, kept apart
# from the accepted sign sequence: ``top_prediction`` is the model's highest-scoring class and can
# be wrong; only ``accepted_label`` (set when the score passes the confidence gate) may feed the
# decoder, text or speech. A rejected frame keeps its top prediction and top-3 candidates.
# ---------------------------------------------------------------------------------------------
STATUS_ACCEPTED = "accepted"
STATUS_LOW_CONFIDENCE = "low_confidence"
STATUS_UNREADABLE = "unreadable"
REASON_BELOW_THRESHOLD = "below_confidence_threshold"
REASON_UNREADABLE = "unreadable_frame"


@dataclass(frozen=True)
class FramePrediction:
    """The raw model output for one sampled frame.

    ``top_3`` is a tuple of ``(label, score)`` pairs, best first (scores are softmax probabilities).
    An unreadable frame has ``top_prediction=None``, ``top_confidence=None`` and ``top_3=()``:
    inference never ran for it, so no prediction is invented.
    """
    frame_index: int
    timestamp_seconds: float
    status: str
    top_prediction: str | None = None
    top_confidence: float | None = None
    top_3: tuple = ()
    rejection_reason: str | None = None
    detail: str | None = None                      # human-readable cause, e.g. why a frame is unreadable

    @property
    def accepted(self) -> bool:
        return self.status == STATUS_ACCEPTED

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "status": self.status,
            "accepted": self.accepted,
            "top_prediction": self.top_prediction,
            "top_confidence": self.top_confidence,
            "top_3_predictions": [{"label": lab, "score": score} for lab, score in self.top_3],
            # The only field downstream sign logic may use: the raw guess, but only if it passed the gate.
            "accepted_label": self.top_prediction if self.accepted else None,
            "rejection_reason": self.rejection_reason,
            "detail": self.detail,
        }


def frame_predictions_from_windows(predictions: list[WindowPrediction], timestamps: list[float],
                                   min_confidence: float) -> list[FramePrediction]:
    """Best-effort frame records for recognizers that only report one window per frame.

    Used only for recognizers without per-frame output (test doubles, legacy landmark models).
    The caller must ensure ``len(predictions) == len(timestamps)``.
    """
    out = []
    for i, (p, t) in enumerate(zip(predictions, timestamps)):
        if p.reason == "invalid_frame":
            out.append(FramePrediction(i, float(t), STATUS_UNREADABLE, rejection_reason=REASON_UNREADABLE))
            continue
        top = p.top_label if p.top_label is not None else p.label
        top_k = p.top_k or (((top, p.confidence),) if top is not None else ())
        if p.label is not None and p.confidence >= min_confidence:
            out.append(FramePrediction(i, float(t), STATUS_ACCEPTED, top, p.confidence, tuple(top_k)))
        else:
            out.append(FramePrediction(i, float(t), STATUS_LOW_CONFIDENCE, top, p.confidence, tuple(top_k),
                                       p.reason or REASON_BELOW_THRESHOLD))
    return out


def build_raw_runs(frames: list[FramePrediction]) -> list[dict]:
    """Collapse consecutive frames with the same ``(status, top_prediction)`` into runs.

    A run is evidence for retrieval/correction: how long the same guess persisted, and how
    confident it was. Accepted and low-confidence frames never merge, so a run is always entirely
    accepted, entirely rejected, or entirely unreadable. Chronological order is preserved.
    """
    runs: list[dict] = []
    for f in frames:
        key = (f.status, f.top_prediction)
        if runs and (runs[-1]["status"], runs[-1]["label"]) == key and runs[-1]["end_frame"] == f.frame_index - 1:
            r = runs[-1]
            r["end_frame"], r["end_seconds"] = f.frame_index, f.timestamp_seconds
            r["frame_count"] += 1
            if f.top_confidence is not None:
                r["_confs"].append(f.top_confidence)
            continue
        runs.append({"label": f.top_prediction, "status": f.status, "accepted": f.accepted,
                     "start_frame": f.frame_index, "end_frame": f.frame_index,
                     "start_seconds": f.timestamp_seconds, "end_seconds": f.timestamp_seconds,
                     "frame_count": 1, "_confs": [f.top_confidence] if f.top_confidence is not None else []})
    for r in runs:
        confs = r.pop("_confs")
        r["mean_confidence"] = sum(confs) / len(confs) if confs else None
        r["max_confidence"] = max(confs) if confs else None
    return runs
