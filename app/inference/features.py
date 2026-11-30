"""Hand-landmark feature vectors shared by training and serving.

Training scripts (``training/``) and the web app import this same module so the
two sides can never disagree about how a landmark set becomes model input.
Pure NumPy: no MediaPipe or ONNX imports here.
"""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21          # MediaPipe hand model landmark count
MAX_HANDS = 2
HAND_DIM = NUM_LANDMARKS * 3
FEATURE_DIM = HAND_DIM * MAX_HANDS   # 126
NORMALIZATION = "wrist_relative_max_abs"


def normalize_hand(points: np.ndarray) -> np.ndarray:
    """Make one hand (21x3) translation- and scale-invariant; return 63 floats."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"expected shape ({NUM_LANDMARKS}, 3), got {pts.shape}")
    rel = pts - pts[0]                       # wrist (landmark 0) becomes the origin
    scale = float(np.max(np.abs(rel)))
    if scale > 1e-6:
        rel = rel / scale
    return rel.reshape(-1)


def hands_to_vector(hands: list[np.ndarray]) -> np.ndarray | None:
    """Combine up to two hands into one 126-float vector.

    Hands are ordered left-to-right by wrist x so ordering is stable between
    frames. A missing second hand is zero-padded. Returns ``None`` when no hand
    was detected: callers must treat that as "nothing to classify", never as a
    prediction.
    """
    if not hands:
        return None
    ordered = sorted(hands, key=lambda h: float(np.asarray(h)[0][0]))[:MAX_HANDS]
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    for slot, hand in enumerate(ordered):
        vec[slot * HAND_DIM:(slot + 1) * HAND_DIM] = normalize_hand(hand)
    return vec
