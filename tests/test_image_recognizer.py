"""Tests for the full-image ONNX recognizer, the runtime labels.json and the model loader.

Preprocessing, thresholding and error handling are tested with small test doubles; model loading,
class mapping and CPU inference use the REAL models/isha_sign.onnx (skipped if it is absent).
Nothing here measures accuracy: the real-image test only checks one supplied dataset image."""
import json
import shutil

import numpy as np

from helpers import (BUNDLE_DIR, MODEL_DIR, ROOT, find_dataset_image, require_real_model, skip)  # noqa: F401
from app.inference import image_recognizer as ir
from app.inference import model_loader
from app.inference.decoder import decode_windows
from app.inference.image_recognizer import (InferenceError, OnnxImageRecognizer, preprocess_rgb)

MEAN = np.array(ir.IMAGENET_MEAN, dtype=np.float32)
STD = np.array(ir.IMAGENET_STD, dtype=np.float32)


def raises(exc_type, fn):
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# ---------------- preprocessing ----------------
def test_preprocess_shape_dtype_and_layout():
    out = preprocess_rgb(np.zeros((480, 640, 3), np.uint8))
    assert out.shape == (3, 224, 224) and out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]


def test_preprocess_pad_rows_are_black_normalized_and_content_rows_are_the_image():
    color = (200, 100, 50)
    frame = np.empty((90, 160, 3), np.uint8)
    frame[:] = color
    out = preprocess_rgb(frame)
    pad_value = (0.0 - MEAN) / STD                       # padding is black, normalized like everything else
    content_value = (np.array(color, np.float32) / 255.0 - MEAN) / STD
    for rows in (slice(0, 28), slice(196, 224)):
        assert np.allclose(out[:, rows, :], pad_value[:, None, None], atol=1e-6)
    assert np.allclose(out[:, 28:196, :], content_value[:, None, None], atol=1e-4)   # 168 content rows


def test_preprocess_does_not_preserve_aspect_ratio_and_keeps_channel_order():
    frame = np.zeros((100, 400, 3), np.uint8)
    frame[:, :, 0] = 255                                  # pure red in RGB order
    out = preprocess_rgb(frame)
    red = (1.0 - MEAN[0]) / STD[0]
    green = (0.0 - MEAN[1]) / STD[1]
    assert np.allclose(out[0, 28:196, :], red, atol=1e-4) and np.allclose(out[1, 28:196, :], green, atol=1e-4)


def test_preprocess_resizes_to_168_by_224_before_padding_orientation():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:120] = 255                                     # top half white, bottom half black
    out = preprocess_rgb(frame)
    white, black = (1.0 - MEAN[0]) / STD[0], (0.0 - MEAN[0]) / STD[0]
    assert out[0, 40, 100] > white - 0.05                 # content top is white (image not flipped)
    assert abs(out[0, 190, 100] - black) < 0.05
    assert ir.PAD_TOP == 28 and ir.PAD_BOTTOM == 28 and ir.RESIZE_HEIGHT + 56 == ir.INPUT_SIZE


def test_preprocess_rejects_invalid_input():
    bad = [None, "x", np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32),
           np.zeros((0, 4, 3), np.uint8), np.zeros((4, 0, 3), np.uint8)]
    for b in bad:
        raises(ir.InvalidFrameError, lambda b=b: preprocess_rgb(b))


# ---------------- recognizer logic with a scripted ONNX session ----------------
class _Inp:
    name = "image"


class ScriptedSession:
    """Returns the given logits row for every input row, and records the batches it was fed."""
    def __init__(self, row, fail=False):
        self.row, self.fail, self.batches = np.asarray(row, np.float32), fail, []

    def get_inputs(self):
        return [_Inp()]

    def run(self, _o, feed):
        if self.fail:
            raise RuntimeError("session exploded")
        x = feed["image"]
        self.batches.append(x.shape)
        return [np.tile(self.row, (x.shape[0], 1))]


LABELS = ["alpha", "beta", "gamma"]
FRAME = np.full((24, 32, 3), 90, np.uint8)


def make(row, **kw):
    return OnnxImageRecognizer(ScriptedSession(row), LABELS, min_confidence=kw.pop("min_confidence", 0.6), **kw)


def test_softmax_is_applied_and_label_comes_from_argmax_index():
    rec = make([0.0, 5.0, 0.0])
    p = rec.recognize_frames([FRAME], [0.0])[0]
    expected = float(np.exp(5) / (np.exp(5) + 2))
    assert p.label == "beta" and abs(p.confidence - expected) < 1e-6 and p.reason is None


def test_below_threshold_is_not_recognized_and_never_guessed():
    rec = make([0.1, 0.2, 0.0])                           # near-uniform
    p = rec.recognize_frames([FRAME], [0.0])[0]
    assert p.label is None and p.reason == "low_confidence" and 0.3 < p.confidence < 0.6
    assert decode_windows([p]) == []


def test_threshold_is_inclusive_and_configurable():
    row = [0.0, 1.0, 0.0]
    conf = float(np.exp(1) / (np.exp(1) + 2))
    assert make(row, min_confidence=conf - 1e-6).recognize_frames([FRAME], [0.0])[0].label == "beta"
    assert make(row, min_confidence=conf + 1e-6).recognize_frames([FRAME], [0.0])[0].label is None


def test_invalid_frame_gives_no_label_and_is_not_sent_to_the_model():
    rec = make([9.0, 0.0, 0.0])
    preds = rec.recognize_frames([np.zeros((3, 3), np.uint8), FRAME], [0.0, 1.0])
    assert preds[0].label is None and preds[0].reason == "invalid_frame" and preds[0].confidence == 0.0
    assert preds[1].label == "alpha"
    assert rec._session.batches == [(1, 3, 224, 224)]


def test_windows_average_probabilities_and_skip_invalid_frames():
    rec = make([9.0, 0.0, 0.0], window_size=3)
    preds = rec.recognize_frames([FRAME, np.zeros((2, 2), np.uint8), FRAME], [0.0, 0.75, 1.5])
    assert len(preds) == 1 and preds[0].label == "alpha" and (preds[0].start, preds[0].end) == (0.0, 1.5)
    assert rec._session.batches == [(2, 3, 224, 224)]


def test_session_failure_raises_instead_of_inventing_a_label():
    rec = OnnxImageRecognizer(ScriptedSession([9, 0, 0], fail=True), LABELS)
    exc = raises(InferenceError, lambda: rec.recognize_frames([FRAME], [0.0]))
    assert "exploded" in str(exc)


def test_wrong_output_shape_and_non_finite_logits_raise():
    raises(InferenceError, lambda: make([1.0, 2.0]).recognize_frames([FRAME], [0.0]))          # 2 logits, 3 labels
    raises(InferenceError, lambda: make([np.nan, 0.0, 0.0]).recognize_frames([FRAME], [0.0]))
    raises(InferenceError, lambda: make([np.inf, 0.0, 0.0]).recognize_frames([FRAME], [0.0]))


def test_mismatched_frames_and_timestamps_raise():
    raises(ValueError, lambda: make([9, 0, 0]).recognize_frames([FRAME, FRAME], [0.0]))


def test_empty_input_gives_no_predictions():
    assert make([9, 0, 0]).recognize_frames([], []) == []


# ---------------- runtime labels.json and class mapping ----------------
def test_runtime_labels_json_has_the_44_classes_in_trained_order():
    require_real_model()
    meta = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    labels = meta["labels"]
    assert len(labels) == 44 and len(set(labels)) == 44
    inp = meta["input"]
    assert inp["type"] == "rgb_image" and inp["color_format"] == "RGB" and (inp["width"], inp["height"]) == (224, 224)
    assert inp["normalization"] == "imagenet" and inp["mean"] == list(ir.IMAGENET_MEAN) and inp["std"] == list(ir.IMAGENET_STD)
    assert 0 < meta["min_confidence"] <= 1
    if (BUNDLE_DIR / "class_labels.json").is_file():
        mapping = json.loads((BUNDLE_DIR / "class_labels.json").read_text(encoding="utf-8"))
        assert all(labels[idx] == name for name, idx in mapping.items())       # index -> name, exactly as trained
        assert sorted(mapping.values()) == list(range(44))
        contract = json.loads((BUNDLE_DIR / "preprocessing_contract.json").read_text(encoding="utf-8"))
        assert labels == contract["class_names"]
    else:
        skip("original training bundle not available for the cross-check")


def test_runtime_labels_are_not_alphabetically_re_derived():
    """The trained order happens to be alphabetical, so check the index->name mapping spot values instead
    of relying on sort order: these indices come straight from class_labels.json."""
    require_real_model()
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["labels"]
    assert (labels[0], labels[12], labels[17], labels[19], labels[43]) == (
        "again", "good morning", "i need help", "keepsmile", "write")


def test_shipped_onnx_is_the_bundled_one():
    require_real_model()
    if not (BUNDLE_DIR / "isha_sign.onnx").is_file():
        skip("original bundle not available")
    assert (MODEL_DIR / "isha_sign.onnx").read_bytes() == (BUNDLE_DIR / "isha_sign.onnx").read_bytes()


# ---------------- loader ----------------
def _runtime_copy(tmp_path):
    require_real_model()
    shutil.copy(MODEL_DIR / "isha_sign.onnx", tmp_path / "isha_sign.onnx")
    shutil.copy(MODEL_DIR / "labels.json", tmp_path / "labels.json")
    return json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))


def _write_labels(tmp_path, meta):
    (tmp_path / "labels.json").write_text(json.dumps(meta), encoding="utf-8")


def test_loader_loads_real_model_on_cpu_without_mediapipe_or_hand_task(tmp_path):
    _runtime_copy(tmp_path)
    assert not (tmp_path / "hand_landmarker.task").exists()
    rec, st = model_loader.load_recognizer(tmp_path)
    assert st.available and st.reason is None and st.labels_count == 44
    assert isinstance(rec, OnnxImageRecognizer) and len(rec.labels) == 44
    assert rec._session.get_providers() == ["CPUExecutionProvider"]


def test_loader_threshold_comes_from_labels_json_and_can_be_overridden(tmp_path):
    meta = _runtime_copy(tmp_path)
    meta["min_confidence"] = 0.7
    _write_labels(tmp_path, meta)
    assert model_loader.load_recognizer(tmp_path)[0].min_confidence == 0.7
    assert model_loader.load_recognizer(tmp_path, min_confidence=0.9)[0].min_confidence == 0.9
    assert model_loader.load_recognizer(tmp_path, min_confidence=1.5)[1].reason == "invalid_labels"


def test_loader_rejects_the_obsolete_landmark_contract(tmp_path):
    meta = _runtime_copy(tmp_path)
    meta["input"] = {"type": "hand_landmarks", "feature_dim": 126, "normalization": "wrist_relative_max_abs"}
    _write_labels(tmp_path, meta)
    rec, st = model_loader.load_recognizer(tmp_path)
    assert rec is None and st.reason == "invalid_labels" and "landmark" in st.message


def test_loader_rejects_wrong_label_count_duplicates_and_bad_contract(tmp_path):
    meta = _runtime_copy(tmp_path)
    cases = {
        "count": {**meta, "labels": meta["labels"][:-1]},
        "duplicate": {**meta, "labels": meta["labels"][:-1] + [meta["labels"][0]]},
        "empty": {**meta, "labels": []},
        "mean": {**meta, "input": {**meta["input"], "mean": [0.5, 0.5, 0.5]}},
        "size": {**meta, "input": {**meta["input"], "width": 128}},
        "color": {**meta, "input": {**meta["input"], "color_format": "BGR"}},
    }
    expected = {"count": "load_error", "duplicate": "invalid_labels", "empty": "invalid_labels",
                "mean": "invalid_labels", "size": "invalid_labels", "color": "invalid_labels"}
    for name, bad in cases.items():
        _write_labels(tmp_path, bad)
        rec, st = model_loader.load_recognizer(tmp_path)
        assert rec is None and st.reason == expected[name], (name, st)
    (tmp_path / "labels.json").write_text("{not json")
    assert model_loader.load_recognizer(tmp_path)[1].reason == "invalid_labels"


def test_loader_reports_corrupt_onnx_and_missing_files(tmp_path):
    meta = _runtime_copy(tmp_path)
    (tmp_path / "isha_sign.onnx").write_bytes(b"not an onnx file")
    rec, st = model_loader.load_recognizer(tmp_path)
    assert rec is None and st.reason == "load_error" and not st.available
    (tmp_path / "isha_sign.onnx").unlink()
    assert model_loader.load_recognizer(tmp_path)[1].reason == "model_missing"
    (tmp_path / "isha_sign.onnx").write_bytes(b"x")
    (tmp_path / "labels.json").unlink()
    assert model_loader.load_recognizer(tmp_path)[1].reason == "labels_missing"


# ---------------- real ONNX inference on CPU ----------------
def _real_recognizer():
    require_real_model()
    rec, st = model_loader.load_recognizer(MODEL_DIR)
    assert st.available, st
    return rec


def test_real_model_outputs_44_logits_and_probabilities_sum_to_one():
    rec = _real_recognizer()
    batch = np.stack([preprocess_rgb(np.full((120, 160, 3), v, np.uint8)) for v in (0, 128, 255)])
    logits = rec._session.run(None, {"image": batch})[0]
    assert logits.shape == (3, 44) and np.all(np.isfinite(logits))
    assert np.allclose(ir.softmax(logits).sum(axis=1), 1.0, atol=1e-5)


def test_real_model_is_deterministic():
    rec = _real_recognizer()
    frame = np.random.default_rng(3).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    a = rec.recognize_frames([frame], [0.0])[0]
    b = rec.recognize_frames([frame], [0.0])[0]
    assert a == b


def test_real_model_rejects_a_blank_frame_at_the_default_threshold():
    """Synthetic input, so this only shows the gate working on this one blank frame. It is NOT evidence
    that frames with a person but no sign are rejected: the model has no 'no sign' class."""
    rec = _real_recognizer()
    p = rec.recognize_frames([np.zeros((240, 320, 3), np.uint8)], [0.0])[0]
    assert p.label is None and p.reason == "low_confidence"


def test_real_image_inference_on_a_supplied_dataset_image():
    found = find_dataset_image()
    if found is None:
        skip("no real dataset image supplied (set ISHA_TEST_IMAGE/ISHA_TEST_IMAGE_LABEL or add "
             "tests/fixtures/real_sign/<label>/<image>.jpg)")
    from PIL import Image
    path, expected = found
    rec = _real_recognizer()
    with Image.open(path) as img:
        frame = np.asarray(img.convert("RGB"))
    p = rec.recognize_frames([frame], [0.0])[0]
    print(f"REAL IMAGE {path.name}: label={p.label} confidence={p.confidence:.4f} reason={p.reason} expected={expected}")
    assert p.label in rec.labels and p.confidence >= rec.min_confidence
    if expected:
        assert p.label == expected


# ---------------- API integration with the real recognizer ----------------
def _real_client():
    require_real_model()
    from app.main import create_app
    return create_app(test_config={"TESTING": True, "MODEL_DIR": str(MODEL_DIR)}).test_client()


def test_api_analyze_with_real_model_keeps_timestamp_validation_and_never_invents_text():
    from helpers import post_analyze
    c = _real_client()
    bad = post_analyze(c, colors=((10, 10, 10), (20, 20, 20)), timestamps=[1.0, 0.5])
    assert bad.status_code == 400 and bad.get_json()["error"] == "timestamps_not_chronological"
    ok = post_analyze(c, colors=((10, 10, 10), (240, 240, 240), (120, 60, 30)), timestamps=[0.0, 1.0, 2.0])
    body = ok.get_json()
    assert ok.status_code == 200 and body["status"] == "ok"
    assert body["summary"]["frames_analyzed"] == 3 and len(body["windows"]) == 3
    assert [w["start"] for w in body["windows"]] == [0.0, 1.0, 2.0]
    for w in body["windows"]:                              # every window is either a real class or a rejection
        assert (w["label"] in c.application.extensions["isha"]["recognizer"].labels) or w["label"] is None
    if not body["tokens"]:
        assert body["text"] == "" and body["outcome"] in ("low_confidence", "invalid_frames")


def test_api_reports_500_without_any_text_when_onnx_fails():
    from helpers import post_analyze, make_client
    rec = OnnxImageRecognizer(ScriptedSession([9, 0, 0], fail=True), LABELS)
    r = post_analyze(make_client(recognizer=rec))
    body = r.get_json()
    assert r.status_code == 500 and body["error"] == "inference_failed"
    assert "text" not in body and "tokens" not in body and "exploded" not in r.get_data(as_text=True)


# ---------------- per-frame diagnostics and confidence-threshold behaviour ----------------
class SequenceSession:
    """Test double: returns the next scripted logits row for each frame in the batch, in order, so one
    recording can contain strong, weak and unreadable frames."""
    def __init__(self, rows):
        self.rows, self.i = [np.asarray(r, np.float32) for r in rows], 0

    def get_inputs(self):
        return [_Inp()]

    def run(self, _o, feed):
        n = feed["image"].shape[0]
        out = np.stack(self.rows[self.i:self.i + n])
        self.i += n
        return [out]


def test_rejected_window_exposes_top_guess_but_never_a_label():
    rec = make([0.1, 0.2, 0.0])                           # near-uniform: best guess is "beta" at about 0.37
    p = rec.recognize_frames([FRAME], [0.0])[0]
    assert p.label is None and p.reason == "low_confidence"        # NOT recognized
    assert p.top_label == "beta"                                    # but the best guess is visible
    assert [lab for lab, _ in p.top_k] == ["beta", "alpha", "gamma"]
    confs = [c for _, c in p.top_k]
    assert confs == sorted(confs, reverse=True) and abs(sum(confs) - 1.0) < 1e-6
    assert p.top_k[0][1] == p.confidence and p.confidence < rec.min_confidence
    assert decode_windows([p]) == []                                # never reaches the output tokens
    d = p.to_dict(rec.min_confidence)
    assert d["label"] is None and d["accepted"] is False and d["top_label"] == "beta"
    assert d["top_k"][0] == {"label": "beta", "confidence": p.confidence}


def test_accepted_window_top_label_equals_label_and_is_flagged_accepted():
    rec = make([0.0, 6.0, 0.0])
    p = rec.recognize_frames([FRAME], [0.0])[0]
    assert p.label == "beta" and p.top_label == "beta" and p.reason is None
    assert p.to_dict(rec.min_confidence)["accepted"] is True


def test_top_k_ties_resolve_to_lowest_index_like_argmax():
    p = make([0.0, 0.0, 0.0]).recognize_frames([FRAME], [0.0])[0]   # exactly uniform probabilities
    assert p.top_label == "alpha" and [lab for lab, _ in p.top_k] == ["alpha", "beta", "gamma"]


def test_unreadable_frame_has_no_top_guess_and_is_never_accepted():
    p = make([9.0, 0.0, 0.0]).recognize_frames([np.zeros((3, 3), np.uint8)], [0.0])[0]
    assert p.label is None and p.top_label is None and p.top_k == () and p.reason == "invalid_frame"
    d = p.to_dict(0.6)
    assert d["accepted"] is False and d["top_k"] == []


def test_accepted_flag_follows_the_threshold_exactly():
    row = [0.0, 1.0, 0.0]
    conf = float(np.exp(1) / (np.exp(1) + 2))
    just_below = make(row, min_confidence=conf - 1e-6).recognize_frames([FRAME], [0.0])[0]
    just_above = make(row, min_confidence=conf + 1e-6).recognize_frames([FRAME], [0.0])[0]
    assert just_below.to_dict(conf - 1e-6)["accepted"] is True and just_below.label == "beta"
    assert just_above.to_dict(conf + 1e-6)["accepted"] is False and just_above.label is None
    assert just_above.top_label == "beta"                          # still visible for diagnosis


def test_decode_endpoint_accepted_flag_uses_threshold_not_just_label():
    """A window with a label but confidence under the threshold is NOT accepted (aggregation agrees)."""
    from app.inference.decoder import WindowPrediction
    w = WindowPrediction(0.0, 0.0, "beta", 0.55)
    assert w.to_dict(0.6)["accepted"] is False and w.to_dict(0.5)["accepted"] is True
    assert decode_windows([w], 0.6) == [] and decode_windows([w], 0.5) == ["beta"]
    assert "accepted" not in w.to_dict()                           # only present when a threshold is given


def test_analyze_low_confidence_recording_reports_every_frame_but_recognizes_nothing():
    from helpers import post_analyze, make_client
    rec = OnnxImageRecognizer(ScriptedSession([0.1, 0.2, 0.0]), LABELS)        # every frame near-uniform
    body = post_analyze(make_client(recognizer=rec), colors=((10, 10, 10), (20, 20, 20), (30, 30, 30)),
                        timestamps=[0.0, 1.0, 2.0]).get_json()
    assert body["outcome"] == "low_confidence" and body["tokens"] == [] and body["text"] == "" and body["segments"] == []
    assert len(body["windows"]) == 3
    for w in body["windows"]:
        assert w["accepted"] is False and w["label"] is None and w["reason"] == "low_confidence"
        assert w["top_label"] == "beta" and 0 < w["confidence"] < 0.6
        assert [c["label"] for c in w["top_k"]] == ["beta", "alpha", "gamma"]
    s = body["summary"]
    assert (s["windows_recognized"], s["windows_rejected"], s["windows_low_confidence"]) == (0, 3, 3)
    assert s["min_confidence"] == 0.6 and 0 < s["max_confidence_rejected"] < 0.6


def test_analyze_mixed_recording_only_accepted_frames_reach_the_text():
    from helpers import post_analyze, make_client
    # frame 0: confident "beta"; frame 1: weak guess "alpha" (rejected); frame 2: confident "gamma"
    session = SequenceSession([[0.0, 6.0, 0.0], [0.30, 0.0, 0.10], [0.0, 0.0, 6.0]])
    body = post_analyze(make_client(recognizer=OnnxImageRecognizer(session, LABELS)),
                        colors=((10, 10, 10), (20, 20, 20), (30, 30, 30)), timestamps=[0.0, 1.0, 2.0]).get_json()
    w = body["windows"]
    assert [x["accepted"] for x in w] == [True, False, True]
    assert [x["label"] for x in w] == ["beta", None, "gamma"]
    assert w[1]["top_label"] == "alpha" and w[1]["reason"] == "low_confidence"
    assert body["tokens"] == ["beta", "gamma"] and "alpha" not in body["text"]      # rejected guess never becomes text
    assert body["partial"] is True and body["summary"]["windows_recognized"] == 2 and body["summary"]["windows_rejected"] == 1


def test_recognize_endpoint_also_flags_accepted_per_window():
    from io import BytesIO
    from helpers import jpeg_bytes, make_client
    c = make_client(recognizer=OnnxImageRecognizer(ScriptedSession([0.1, 0.2, 0.0]), LABELS))
    r = c.post("/api/sign/recognize", data={"frames": [(BytesIO(jpeg_bytes()), "f.jpg")]}, content_type="multipart/form-data")
    w = r.get_json()["windows"][0]
    assert r.status_code == 200 and w["accepted"] is False and w["top_label"] == "beta" and w["label"] is None
    assert r.get_json()["tokens"] == [] and r.get_json()["text"] == ""


def test_confidence_threshold_is_still_the_untouched_default_of_0_6():
    require_real_model()
    assert json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["min_confidence"] == 0.6
    rec, st = model_loader.load_recognizer(MODEL_DIR)
    assert st.available and rec.min_confidence == 0.6


def test_real_model_rejected_frame_exposes_a_real_top_guess():
    """Real ONNX model on a synthetic blank frame: the gate rejects it, yet the best guess is reported."""
    rec = _real_recognizer()
    p = rec.recognize_frames([np.zeros((240, 320, 3), np.uint8)], [0.0])[0]
    assert p.label is None and p.reason == "low_confidence"
    assert p.top_label in rec.labels and len(p.top_k) == 3 and all(lab in rec.labels for lab, _ in p.top_k)
    assert p.top_k[0] == (p.top_label, p.confidence) and p.confidence < rec.min_confidence


def _load_check_image_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("isha_check_image", ROOT / "training" / "07_check_image.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_image_script_direct_app_and_http_paths_agree(tmp_path):
    """Synthetic image: proves the three inference paths agree and the script reports honestly. It says
    nothing about accuracy on real signs (see the real-image test above for that)."""
    import contextlib
    import io
    from PIL import Image
    require_real_model()
    rng = np.random.default_rng(5)
    path = tmp_path / "synthetic.jpg"
    Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(path, quality=90)
    mod = _load_check_image_script()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = mod.main([str(path), "--mirror"])
    text = out.getvalue()
    assert code == 0, text
    assert text.count("AGREE") >= 2 and "DISAGREE" not in text and "identical order" in text
    assert "mirrored image" in text and ("ACCEPTED" in text or "REJECTED" in text)
    with contextlib.redirect_stdout(io.StringIO()):
        assert mod.main([str(tmp_path / "missing.jpg")]) == 2
