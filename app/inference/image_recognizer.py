"""Full-image ONNX sign classifier (MobileNetV3-Small, 44 static-sign classes).

This is NOT the landmark pipeline. Frames go straight into the network as images:

1. RGB image in (``uint8`` ``H x W x 3``, as produced by ``app/api/sign.py``)
2. resize to height 168, width 224 (aspect ratio is NOT preserved; this matches training)
3. pad 28 black pixels at the top and bottom -> 224 x 224
4. scale to float32 in [0, 1]
5. normalize with ImageNet mean / std
6. ONNX Runtime (CPU) -> 44 logits -> softmax

The class order comes from ``labels.json`` (generated from the trained model's
``class_labels.json``); nothing here sorts or re-derives it.

Failure policy: a frame that cannot be used yields a window with ``label=None`` and a
``reason``; an ONNX failure raises :class:`InferenceError`. A label is only ever returned
when the model produced finite probabilities and the confidence gate was passed.

Diagnostics: every window that reached the model also carries ``top_label`` and the top-3
``top_k`` guesses, including windows rejected by the confidence gate. Those are for display
only; ``label`` stays ``None`` for a rejected window, so nothing downstream can mistake a
low-confidence guess for a recognized sign.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from .decoder import (REASON_BELOW_THRESHOLD, REASON_UNREADABLE, STATUS_ACCEPTED, STATUS_LOW_CONFIDENCE,
                      STATUS_UNREADABLE, FramePrediction, WindowPrediction)
from .windowing import make_windows

log = logging.getLogger("isha.image_recognizer")

BATCH_SIZE = 32                                # frames per ONNX call (bounds memory on long clips)
TOP_K = 3                                      # best guesses kept per window, for diagnostics only
INPUT_SIZE = 224
RESIZE_HEIGHT = 168
RESIZE_WIDTH = 224
PAD_TOP = PAD_BOTTOM = (INPUT_SIZE - RESIZE_HEIGHT) // 2     # 28
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Resampling filter is not recorded in the training bundle; bilinear matches torchvision's
# default for PIL images. Verify against a Colab-produced reference tensor (see MODEL_CONTRACT.md).
RESAMPLE = Image.BILINEAR

_MEAN = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


class InferenceError(RuntimeError):
    """ONNX Runtime failed or returned something unusable. Never converted into a label."""


class InvalidFrameError(ValueError):
    """The frame is not a usable RGB image."""


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def preprocess_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert one RGB frame to the model input: float32 ``[3, 224, 224]``.

    Raises :class:`InvalidFrameError` for anything that is not a non-empty ``uint8`` ``H x W x 3`` array.
    """
    if not isinstance(frame, np.ndarray):
        raise InvalidFrameError("frame must be a NumPy array")
    if frame.dtype != np.uint8:
        raise InvalidFrameError(f"frame must be uint8, got {frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidFrameError(f"frame must have shape (H, W, 3), got {frame.shape}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise InvalidFrameError("frame is empty")

    resized = Image.fromarray(np.ascontiguousarray(frame), "RGB").resize((RESIZE_WIDTH, RESIZE_HEIGHT), RESAMPLE)
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)       # black padding, before normalization
    canvas[PAD_TOP:PAD_TOP + RESIZE_HEIGHT, :, :] = np.asarray(resized)
    chw = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray((chw - _MEAN) / _STD, dtype=np.float32)


class OnnxImageRecognizer:
    """Classifies whole frames with the image model, window by window.

    Satisfies the ``Recognizer`` protocol in ``recognizer.py`` (``labels``, ``min_confidence``,
    ``display``, ``recognize_frames``), so the API and pipeline are unchanged. With
    ``window_size > 1`` the softmax probabilities of the usable frames in a window are averaged.
    """

    def __init__(self, session, labels: list[str], min_confidence: float = 0.6,
                 display: dict | None = None, window_size: int = 1, stride: int | None = None):
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self.labels = list(labels)
        self.min_confidence = float(min_confidence)
        self.display = display or {}
        self.window_size = window_size
        self._stride = stride

    def _probabilities(self, batch: np.ndarray) -> np.ndarray:
        try:
            logits = np.asarray(self._session.run(None, {self._input_name: batch})[0])
        except Exception as exc:
            raise InferenceError(f"ONNX Runtime failed: {exc}") from exc
        if logits.shape != (batch.shape[0], len(self.labels)):
            raise InferenceError(f"model output shape {logits.shape} does not match "
                                 f"({batch.shape[0]}, {len(self.labels)})")
        if not np.all(np.isfinite(logits)):
            raise InferenceError("model produced non-finite logits")
        return softmax(logits.astype(np.float64))

    def _score_frames(self, frames) -> tuple[list, list]:
        """Per-frame softmax probabilities (``None`` for an unreadable frame) and the error text of each
        unreadable frame. Softmax is applied exactly once, inside :meth:`_probabilities`."""
        probs: list = [None] * len(frames)
        errors: list = [None] * len(frames)
        tensors, index = [], []
        for i, f in enumerate(frames):
            try:
                tensors.append(preprocess_rgb(f))
                index.append(i)
            except InvalidFrameError as exc:
                log.warning("Frame %d unusable: %s", i, exc)
                errors[i] = str(exc)
        for s in range(0, len(tensors), BATCH_SIZE):
            chunk = self._probabilities(np.stack(tensors[s:s + BATCH_SIZE]))
            for j, row in enumerate(chunk):
                probs[index[s + j]] = row
        return probs, errors

    def _top(self, probs: np.ndarray) -> tuple:
        """``(top_k, idx)``: best ``TOP_K`` ``(label, score)`` pairs. Stable sort on -probs, so ties
        resolve to the lowest class index, exactly like ``np.argmax``."""
        order = np.argsort(-probs, kind="stable")[:TOP_K]
        return tuple((self.labels[int(i)], float(probs[int(i)])) for i in order), int(order[0])

    def _frame_prediction(self, i: int, t: float, probs, error) -> FramePrediction:
        if probs is None:
            return FramePrediction(i, t, STATUS_UNREADABLE, rejection_reason=REASON_UNREADABLE, detail=error)
        top_k, idx = self._top(probs)
        conf = float(probs[idx])
        if conf >= self.min_confidence:
            return FramePrediction(i, t, STATUS_ACCEPTED, self.labels[idx], conf, top_k)
        return FramePrediction(i, t, STATUS_LOW_CONFIDENCE, self.labels[idx], conf, top_k, REASON_BELOW_THRESHOLD)

    def _windows(self, frame_probs: list, timestamps) -> list[WindowPrediction]:
        predictions: list[WindowPrediction] = []
        for start, end in make_windows(len(frame_probs), self.window_size, self._stride):
            t0, t1 = float(timestamps[start]), float(timestamps[end - 1])
            batch = [p for p in frame_probs[start:end] if p is not None]
            if not batch:
                predictions.append(WindowPrediction(t0, t1, None, 0.0, "invalid_frame"))
                continue
            probs = np.mean(np.stack(batch), axis=0)       # mean of per-frame softmax outputs
            top_k, idx = self._top(probs)
            conf = float(probs[idx])
            top_label = self.labels[idx]
            # ``label`` is only set when the confidence gate is passed. The top guess of a rejected
            # window is kept in ``top_label``/``top_k`` for diagnostics and is never used as output.
            if conf < self.min_confidence:
                predictions.append(WindowPrediction(t0, t1, None, conf, "low_confidence", top_label, top_k))
            else:
                predictions.append(WindowPrediction(t0, t1, top_label, conf, None, top_label, top_k))
        return predictions

    def recognize_with_frames(self, frames, timestamps) -> tuple[list[FramePrediction], list[WindowPrediction]]:
        """One inference pass -> ``(raw frame queue, window predictions)``.

        The frame queue has exactly one record per input frame, in input (chronological) order, each
        holding the model's own top-3 whether or not it passed the confidence gate. The windows are
        what aggregation and the accepted sign sequence are built from.
        """
        if len(frames) != len(timestamps):
            raise ValueError("frames and timestamps must have the same length")
        probs, errors = self._score_frames(frames)
        queue = [self._frame_prediction(i, float(t), p, e) for i, (t, p, e) in enumerate(zip(timestamps, probs, errors))]
        return queue, self._windows(probs, timestamps)

    def predict_frames(self, frames, timestamps) -> list[FramePrediction]:
        """The raw per-frame prediction queue (see :meth:`recognize_with_frames`)."""
        return self.recognize_with_frames(frames, timestamps)[0]

    def recognize_frames(self, frames, timestamps):
        return self.recognize_with_frames(frames, timestamps)[1]
