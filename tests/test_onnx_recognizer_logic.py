"""Logic tests for OnnxSignRecognizer using TEST DOUBLES for the ONNX session and
landmark extractor. They verify windowing, softmax averaging and the confidence gate;
they do NOT prove that a real trained model works."""
import numpy as np

from helpers import ROOT  # noqa: F401
from app.inference.decoder import decode_windows
from app.inference.recognizer import OnnxSignRecognizer


class _Inp:
    name = "landmarks"


class FakeSession:
    """Favours class 0 when landmark 1's x is positive, else class 1. ``scale`` sets how
    confident the logits are (small scale -> low confidence)."""
    def __init__(self, scale=8.0):
        self.scale = scale

    def get_inputs(self):
        return [_Inp()]

    def run(self, _outputs, feed):
        x = feed["landmarks"]
        sign = np.where(x[:, 3] > 0, 1.0, -1.0)           # feature 3 = landmark 1, x
        return [np.stack([sign * self.scale, -sign * self.scale], axis=1).astype(np.float32)]


class FakeExtractor:
    """Frame value decides the 'hands': 0 -> none, 1 -> hand pointing right, 2 -> pointing left."""
    def extract(self, frame):
        kind = int(frame.flat[0])
        if kind == 0:
            return []
        hand = np.zeros((21, 3), dtype=np.float32)
        hand[:, 0] = np.linspace(0, 1 if kind == 1 else -1, 21)
        hand[:, 1] = np.linspace(0, 1, 21)
        return [hand]


def frame(kind):
    return np.full((4, 4, 3), kind, dtype=np.uint8)


def make(**kw):
    return OnnxSignRecognizer(FakeSession(), ["alpha", "beta"], FakeExtractor(), min_confidence=0.6, **kw)


def test_no_hand_gives_no_label_and_reason():
    preds = make().recognize_frames([frame(0)], [0.0])
    assert preds[0].label is None and preds[0].reason == "no_hand_detected" and preds[0].confidence == 0.0


def test_confident_frames_map_to_labels():
    preds = make().recognize_frames([frame(1), frame(2)], [0.0, 0.75])
    assert [p.label for p in preds] == ["alpha", "beta"]
    assert all(p.confidence > 0.99 for p in preds)
    assert decode_windows(preds) == ["alpha", "beta"]


def test_low_confidence_is_rejected_not_guessed():
    rec = OnnxSignRecognizer(FakeSession(scale=0.05), ["alpha", "beta"], FakeExtractor(), min_confidence=0.6)
    p = rec.recognize_frames([frame(1)], [0.0])[0]
    assert p.label is None and p.reason == "low_confidence" and 0.4 < p.confidence < 0.6


def test_windows_average_over_frames_and_skip_empty_frames():
    rec = make(window_size=3)
    preds = rec.recognize_frames([frame(1), frame(0), frame(1)], [0.0, 0.75, 1.5])
    assert len(preds) == 1 and preds[0].label == "alpha"
    assert (preds[0].start, preds[0].end) == (0.0, 1.5)
