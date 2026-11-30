import numpy as np

from helpers import ROOT  # noqa: F401  (sets sys.path)
from app.inference import model_loader
from app.inference.decoder import WindowPrediction, decode_windows
from app.inference.features import FEATURE_DIM, hands_to_vector, normalize_hand
from app.inference.text_builder import build_text
from app.inference.windowing import make_windows


def wp(label, conf=0.9):
    return WindowPrediction(0, 0, label, conf)


# ---- windowing ----
def test_windows_non_overlapping_and_remainder():
    assert make_windows(5, 2) == [(0, 2), (2, 4), (4, 5)]


def test_windows_overlap_and_short_sequences():
    assert make_windows(4, 2, 1) == [(0, 2), (1, 3), (2, 4)]
    assert make_windows(1, 3) == [(0, 1)]
    assert make_windows(0, 2) == []


def test_windows_reject_bad_args():
    for args in ((3, 0), (3, 1, 0)):
        try:
            make_windows(*args)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {args}")


# ---- decoder ----
def test_decode_collapses_runs_and_respects_gaps():
    preds = [wp("a"), wp("a"), wp(None, 0.0), wp("a"), wp("b")]
    assert decode_windows(preds) == ["a", "a", "b"]


def test_decode_drops_low_confidence():
    assert decode_windows([wp("a", 0.4), wp("b", 0.59)], min_confidence=0.6) == []


def test_decode_min_run_filters_flicker():
    preds = [wp("a"), wp("b"), wp("b"), wp("c")]
    assert decode_windows(preds, min_run=2) == ["b"]


def test_decode_empty():
    assert decode_windows([]) == []


# ---- text builder ----
def test_text_empty_and_sentence_case():
    assert build_text([]) == ""
    assert build_text(["please", "wait"]) == "Please wait."


def test_text_question_detection_and_pronoun():
    assert build_text(["where"]) == "Where?"
    assert build_text(["i need help"]) == "I need help."
    assert build_text(["good morning"]) == "Good morning."


def test_text_uses_display_map():
    display = {"hru": {"text": "how are you", "type": "question"}}
    assert build_text(["hru"], display) == "How are you?"
    assert build_text(["x"], {"x": {"text": "Yes", "type": "question"}}) == "Yes?"


# ---- features ----
def test_normalize_hand_is_translation_and_scale_invariant():
    rng = np.random.default_rng(1)
    hand = rng.random((21, 3)).astype(np.float32)
    moved = hand * 3.0 + np.array([5.0, -2.0, 1.0], dtype=np.float32)
    assert np.allclose(normalize_hand(hand), normalize_hand(moved), atol=1e-5)


def test_hands_to_vector_shapes_and_none():
    rng = np.random.default_rng(2)
    assert hands_to_vector([]) is None
    one = hands_to_vector([rng.random((21, 3))])
    two = hands_to_vector([rng.random((21, 3)), rng.random((21, 3))])
    assert one.shape == (FEATURE_DIM,) and two.shape == (FEATURE_DIM,)
    assert np.all(one[63:] == 0) and np.any(two[63:] != 0)


def test_hands_to_vector_orders_left_to_right():
    a = np.zeros((21, 3)); a[:, 1] = np.arange(21)          # wrist x = 0
    b = np.zeros((21, 3)); b[:, 0] += 0.9; b[:, 1] = np.arange(21) * 2
    assert np.array_equal(hands_to_vector([b, a]), hands_to_vector([a, b]))


# ---- model loader: every unavailable state is reported, never faked ----
# (Image-model loader tests, including the obsolete landmark contract, live in test_image_recognizer.py.)
def test_loader_missing_model(tmp_path):
    rec, st = model_loader.load_recognizer(tmp_path)
    assert rec is None and not st.available and st.reason == "model_missing"
    assert st.message.startswith("Sign recognition model not available")


def test_loader_missing_labels(tmp_path):
    (tmp_path / "isha_sign.onnx").write_bytes(b"x")
    rec, st = model_loader.load_recognizer(tmp_path)
    assert rec is None and st.reason == "labels_missing"


def test_loader_rejects_malformed_json(tmp_path):
    (tmp_path / "isha_sign.onnx").write_bytes(b"x")
    (tmp_path / "labels.json").write_text("{not json")
    assert model_loader.load_recognizer(tmp_path)[1].reason == "invalid_labels"
