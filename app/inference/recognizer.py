"""Sign recognizer interface and its ONNX implementation."""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .decoder import WindowPrediction
from .features import hands_to_vector
from .windowing import make_windows

log = logging.getLogger("isha.recognizer")


class Recognizer(Protocol):
    """What the API layer needs from any recognizer."""
    labels: list[str]
    min_confidence: float
    display: dict

    def recognize_frames(self, frames: list[np.ndarray], timestamps: list[float]) -> list[WindowPrediction]:
        ...


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxSignRecognizer:
    """Classifies hand-landmark vectors with an ONNX model, window by window.

    Model contract (see docs/MODEL_CONTRACT.md): input float32 ``[N, 126]``,
    output logits ``[N, len(labels)]``.
    """

    def __init__(self, session, labels: list[str], extractor, min_confidence: float = 0.6,
                 display: dict | None = None, window_size: int = 1, stride: int | None = None):
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self.labels = labels
        self._extractor = extractor
        self.min_confidence = min_confidence
        self.display = display or {}
        self.window_size = window_size
        self._stride = stride

    def recognize_frames(self, frames, timestamps):
        vectors = [hands_to_vector(self._extractor.extract(f)) for f in frames]
        predictions: list[WindowPrediction] = []
        for start, end in make_windows(len(frames), self.window_size, self._stride):
            t0, t1 = float(timestamps[start]), float(timestamps[end - 1])
            batch = [v for v in vectors[start:end] if v is not None]
            if not batch:
                predictions.append(WindowPrediction(t0, t1, None, 0.0, "no_hand_detected"))
                continue
            logits = self._session.run(None, {self._input_name: np.stack(batch).astype(np.float32)})[0]
            probs = _softmax(np.asarray(logits)).mean(axis=0)
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if conf < self.min_confidence:
                predictions.append(WindowPrediction(t0, t1, None, conf, "low_confidence"))
            else:
                predictions.append(WindowPrediction(t0, t1, self.labels[idx], conf))
        return predictions
