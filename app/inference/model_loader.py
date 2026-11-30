"""Locate and load the trained sign model, reporting exactly why it is unavailable.

Expected files in the model directory:

* ``isha_sign.onnx``  MobileNetV3-Small image classifier (input ``[N, 3, 224, 224]``, output ``[N, n_labels]``)
* ``labels.json``     label list (in the model's output order), input contract, threshold, display text

No MediaPipe and no ``hand_landmarker.task`` are needed. A ``labels.json`` that declares the old
landmark contract is rejected (``invalid_labels``) rather than silently run on the wrong input.
If anything is missing the app keeps running and reports ``available: false``.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from .image_recognizer import (IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, OnnxImageRecognizer)
from .recognizer import Recognizer

log = logging.getLogger("isha.model")

MODEL_FILENAME = "isha_sign.onnx"
LABELS_FILENAME = "labels.json"
UNAVAILABLE_MESSAGE = "Sign recognition model not available"
INPUT_TYPE = "rgb_image"


@dataclass(frozen=True)
class ModelStatus:
    available: bool
    reason: str | None
    message: str
    labels_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _unavailable(reason: str, detail: str) -> tuple[None, ModelStatus]:
    log.warning("Sign model unavailable (%s): %s", reason, detail)
    return None, ModelStatus(False, reason, f"{UNAVAILABLE_MESSAGE}. {detail}")


def _close(values, expected) -> bool:
    return (isinstance(values, (list, tuple)) and len(values) == len(expected)
            and all(isinstance(v, (int, float)) and abs(float(v) - e) < 1e-6 for v, e in zip(values, expected)))


def _check_input_contract(contract: dict) -> None:
    """Raise ValueError unless ``labels.json`` declares exactly the preprocessing this app implements."""
    if contract.get("type") != INPUT_TYPE:
        raise ValueError(f"input.type must be '{INPUT_TYPE}' (got {contract.get('type')!r}); "
                         "landmark models are not supported by this app version")
    if contract.get("color_format") != "RGB":
        raise ValueError("input.color_format must be 'RGB'")
    if contract.get("width") != INPUT_SIZE or contract.get("height") != INPUT_SIZE:
        raise ValueError(f"input width/height must be {INPUT_SIZE}")
    if contract.get("normalization") != "imagenet":
        raise ValueError("input.normalization must be 'imagenet'")
    if not _close(contract.get("mean"), IMAGENET_MEAN) or not _close(contract.get("std"), IMAGENET_STD):
        raise ValueError("input mean/std do not match the ImageNet values this app applies")


def load_recognizer(model_dir: str | Path, window_size: int = 1,
                    min_confidence: float | None = None) -> tuple[Recognizer | None, ModelStatus]:
    """Return ``(recognizer, status)``. ``recognizer`` is ``None`` unless fully loaded.

    ``min_confidence`` (when given) overrides the threshold stored in ``labels.json``.
    """
    model_dir = Path(model_dir)
    model_path = model_dir / MODEL_FILENAME
    labels_path = model_dir / LABELS_FILENAME

    if not model_path.is_file():
        return _unavailable("model_missing", f"No trained model file ({MODEL_FILENAME}) was found.")
    if not labels_path.is_file():
        return _unavailable("labels_missing", f"{LABELS_FILENAME} was not found next to the model.")

    try:
        meta = json.loads(labels_path.read_text(encoding="utf-8"))
        raw_labels = meta["labels"]
        if not isinstance(raw_labels, list) or not all(isinstance(x, str) and x.strip() for x in raw_labels):
            raise ValueError("labels must be a list of non-empty strings")
        labels = list(raw_labels)
        if not labels:
            raise ValueError("labels list is empty")
        if len(set(labels)) != len(labels):
            raise ValueError("labels contain duplicates")
        _check_input_contract(meta.get("input") or {})
        threshold = meta.get("min_confidence", 0.6) if min_confidence is None else min_confidence
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("min_confidence must be a number")
        threshold = float(threshold)
        if not 0.0 < threshold <= 1.0:
            raise ValueError("min_confidence must be in (0, 1]")
        display = meta.get("display", {})
        if not isinstance(display, dict):
            raise ValueError("display must be an object")
    except Exception as exc:  # malformed JSON, wrong types, contract mismatch
        return _unavailable("invalid_labels", f"{LABELS_FILENAME} is invalid: {exc}")

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        in_shape = session.get_inputs()[0].shape
        out_shape = session.get_outputs()[0].shape
        if len(in_shape) != 4 or in_shape[1:] != [3, INPUT_SIZE, INPUT_SIZE]:
            raise ValueError(f"model input shape is {in_shape}, expected [N, 3, {INPUT_SIZE}, {INPUT_SIZE}]")
        n_out = out_shape[-1]
        if not isinstance(n_out, int):
            raise ValueError(f"model output size is not fixed ({out_shape}); cannot check it against labels.json")
        if n_out != len(labels):
            raise ValueError(f"model outputs {n_out} classes but labels.json lists {len(labels)}")
    except Exception as exc:
        return _unavailable("load_error", f"Model failed to load: {exc}")

    recognizer = OnnxImageRecognizer(session, labels, min_confidence=threshold, display=display,
                                     window_size=window_size)
    log.info("Sign model loaded with %d labels (min_confidence=%.2f)", len(labels), threshold)
    return recognizer, ModelStatus(True, None, "Sign recognition model loaded.", len(labels))
