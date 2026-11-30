"""MediaPipe hand-landmark extraction (optional dependency).

MediaPipe is only imported when an extractor is constructed, so the web app
starts fine without it. The same class is used by ``training/02_extract_landmarks.py``
so training and serving extract landmarks identically.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

HAND_TASK_FILENAME = "hand_landmarker.task"


class MediaPipeHandExtractor:
    """Detect up to two hands in an RGB image and return 21x3 landmark arrays."""

    def __init__(self, task_path: str | Path):
        import mediapipe as mp                                # optional dependency
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()   # the landmarker is not documented as thread-safe

    def extract(self, rgb: np.ndarray) -> list[np.ndarray]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb, dtype=np.uint8))
        with self._lock:
            result = self._landmarker.detect(image)
        return [np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
                for hand in result.hand_landmarks]


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
        return True
    except Exception:
        return False
