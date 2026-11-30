"""Tests for the raw frame-by-frame prediction queue.

Logic (thresholds, ordering, softmax, statuses) uses scripted ONNX sessions so exact expectations are
known; class mapping and batching also run against the REAL models/isha_sign.onnx (skipped if absent).
Nothing here measures accuracy on real signs.
"""
import json

import numpy as np

from helpers import BUNDLE_DIR, MODEL_DIR, FakeRecognizer, analyze_form, make_client, require_real_model
from app.inference import image_recognizer as ir
from app.inference import model_loader
from app.inference.decoder import FramePrediction, build_raw_runs, decode_windows
from app.inference.image_recognizer import OnnxImageRecognizer
from app.inference.pipeline import RecordingMeta, analyze_frames

LABELS = ["alpha", "beta", "gamma"]
FRAME = np.full((24, 32, 3), 120, np.uint8)                 # a readable frame
BAD = np.zeros((3, 3), np.uint8)                            # unreadable: not H x W x 3


class _Inp:
    name = "image"


class RowsSession:
    """Test double for an ONNX session: returns the next scripted logits row for each frame in the batch."""
    def __init__(self, rows):
        self.rows, self.i, self.batches = [np.asarray(r, np.float32) for r in rows], 0, []

    def get_inputs(self):
        return [_Inp()]

    def run(self, _o, feed):
        n = feed["image"].shape[0]
        self.batches.append(n)
        out = np.stack(self.rows[self.i:self.i + n])
        self.i += n
        return [out]


def rec_for(rows, **kw):
    return OnnxImageRecognizer(RowsSession(rows), LABELS, **kw)


STRONG_BETA, STRONG_GAMMA = [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]
WEAK_ALPHA = [0.30, 0.0, 0.10]                              # softmax top about 0.38 -> below 0.60


def softmax(x):
    e = np.exp(np.asarray(x, np.float64) - np.max(x))
    return e / e.sum()


# 1. high-confidence prediction is in the queue and accepted
def test_high_confidence_frame_is_in_the_queue_and_accepted():
    q = rec_for([STRONG_BETA]).predict_frames([FRAME], [0.0])
    assert len(q) == 1
    f = q[0]
    assert (f.frame_index, f.timestamp_seconds, f.status) == (0, 0.0, "accepted")
    assert f.accepted and f.top_prediction == "beta" and f.top_confidence >= 0.6 and f.rejection_reason is None
    d = f.to_dict()
    assert d["accepted"] is True and d["accepted_label"] == "beta" and d["top_prediction"] == "beta"


# 2. low-confidence prediction keeps top label, confidence and top-3
def test_low_confidence_frame_keeps_top_label_confidence_and_top3():
    f = rec_for([WEAK_ALPHA]).predict_frames([FRAME], [0.5])[0]
    expected = softmax(WEAK_ALPHA)
    assert f.status == "low_confidence" and not f.accepted and f.rejection_reason == "below_confidence_threshold"
    assert f.top_prediction == "alpha" and abs(f.top_confidence - expected[0]) < 1e-6 and f.top_confidence < 0.6
    assert [lab for lab, _ in f.top_3] == ["alpha", "gamma", "beta"]
    assert np.allclose([s for _, s in f.top_3], sorted(expected, reverse=True), atol=1e-6)
    d = f.to_dict()
    assert d["top_prediction"] == "alpha" and d["accepted_label"] is None and d["accepted"] is False
    assert [c["label"] for c in d["top_3_predictions"]] == ["alpha", "gamma", "beta"]


# 3. low-confidence is visible in the raw sequence but excluded from the accepted sequence
def test_low_confidence_is_in_raw_queue_but_not_in_accepted_sequence():
    rec = rec_for([STRONG_BETA, WEAK_ALPHA, STRONG_GAMMA])
    body = analyze_frames(rec, [FRAME] * 3, [0.0, 0.25, 0.5], RecordingMeta(1.0, 5000, "video/webm", 0.25))
    raw = [f["top_prediction"] for f in body["frame_predictions"]]
    assert raw == ["beta", "alpha", "gamma"]                                   # raw: every frame's guess
    assert body["tokens"] == ["beta", "gamma"] and "alpha" not in body["text"]  # accepted: only the passes
    assert [f["accepted_label"] for f in body["frame_predictions"]] == ["beta", None, "gamma"]
    assert [r["status"] for r in body["raw_runs"]] == ["accepted", "low_confidence", "accepted"]


def test_api_response_keeps_raw_and_accepted_separate_and_speech_text_excludes_guesses():
    rec = rec_for([STRONG_BETA, WEAK_ALPHA, STRONG_GAMMA])
    c = make_client(recognizer=rec)
    body = c.post("/api/sign/analyze", **{"data": analyze_form(colors=((1, 1, 1), (2, 2, 2), (3, 3, 3)), timestamps=[0.0, 1.0, 2.0]),
                                          "content_type": "multipart/form-data"}).get_json()
    assert [f["top_prediction"] for f in body["frame_predictions"]] == ["beta", "alpha", "gamma"]
    assert body["tokens"] == ["beta", "gamma"] and "alpha" not in body["text"]
    assert body["summary"]["frames_accepted"] == 2 and body["summary"]["frames_low_confidence"] == 1
    assert body["summary"]["frames_unreadable"] == 0
    json.dumps(body)                                                           # whole response is JSON-safe


def test_all_low_confidence_recording_has_full_raw_queue_but_no_text():
    rec = rec_for([WEAK_ALPHA] * 4)
    body = analyze_frames(rec, [FRAME] * 4, [0.0, 0.25, 0.5, 0.75], RecordingMeta(1.0, 5000, "video/webm", 0.25))
    assert body["outcome"] == "low_confidence" and body["tokens"] == [] and body["text"] == ""
    assert len(body["frame_predictions"]) == 4 and all(f["top_prediction"] == "alpha" for f in body["frame_predictions"])
    assert len(body["raw_runs"]) == 1 and body["raw_runs"][0]["frame_count"] == 4     # merged repeat


# 4. unreadable frame is distinguishable from low confidence
def test_unreadable_frame_is_distinct_from_low_confidence_and_invents_no_prediction():
    rec = rec_for([WEAK_ALPHA, STRONG_BETA])
    q = rec.predict_frames([FRAME, BAD, FRAME], [0.0, 0.25, 0.5])
    assert [f.status for f in q] == ["low_confidence", "unreadable", "accepted"]
    u = q[1]
    assert u.top_prediction is None and u.top_confidence is None and u.top_3 == () and not u.accepted
    assert u.rejection_reason == "unreadable_frame" and u.detail and "shape" in u.detail
    assert q[0].top_prediction == "alpha" and q[0].rejection_reason == "below_confidence_threshold"
    assert u.to_dict()["accepted_label"] is None and u.to_dict()["top_3_predictions"] == []
    # the scripted rows were consumed only by the two readable frames, so alignment is intact
    assert q[2].top_prediction == "beta"


# 5. chronological order
def test_queue_is_in_frame_and_timestamp_order():
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    q = rec_for([STRONG_BETA, WEAK_ALPHA, STRONG_GAMMA, STRONG_BETA]).predict_frames(
        [FRAME, FRAME, BAD, FRAME, FRAME], ts)
    assert [f.frame_index for f in q] == [0, 1, 2, 3, 4]
    assert [f.timestamp_seconds for f in q] == ts and ts == sorted(ts)


# 6. no frame disappears
def test_every_frame_has_exactly_one_record_whatever_the_window_size_or_outcome():
    ts = [i * 0.25 for i in range(7)]
    frames = [FRAME, FRAME, BAD, FRAME, FRAME, BAD, FRAME]
    rows = [STRONG_BETA, WEAK_ALPHA, STRONG_GAMMA, WEAK_ALPHA, STRONG_BETA]       # 5 readable frames
    for window_size in (1, 3, 4):
        rec = rec_for(rows, window_size=window_size)
        q, windows = rec.recognize_with_frames(frames, ts)
        assert len(q) == len(frames) == 7 and [f.frame_index for f in q] == list(range(7))
        assert sum(f.status == "unreadable" for f in q) == 2
    q1, w1 = rec_for(rows, window_size=1).recognize_with_frames(frames, ts)
    q4, w4 = rec_for(rows, window_size=4).recognize_with_frames(frames, ts)
    assert len(w4) < len(w1) and len(q4) == len(q1)                              # windows merge frames; the queue does not
    assert [f.to_dict() for f in q4] == [f.to_dict() for f in q1]                # queue independent of windowing


def test_queue_survives_batch_boundaries_with_per_frame_alignment():
    n = ir.BATCH_SIZE * 2 + 5                                                    # forces three ONNX calls
    rows = [[6.0 if k == i % 3 else 0.0 for k in range(3)] for i in range(n)]
    sess = RowsSession(rows)
    q = OnnxImageRecognizer(sess, LABELS).predict_frames([FRAME] * n, [i * 0.25 for i in range(n)])
    assert sess.batches == [ir.BATCH_SIZE, ir.BATCH_SIZE, 5]
    assert [f.top_prediction for f in q] == [LABELS[i % 3] for i in range(n)]    # frame i got row i


def test_window_predictions_match_frame_queue_at_window_size_one():
    rec = rec_for([STRONG_BETA, WEAK_ALPHA])
    q, w = rec.recognize_with_frames([FRAME, FRAME], [0.0, 1.0])
    for f, win in zip(q, w):
        assert win.top_label == f.top_prediction and abs(win.confidence - f.top_confidence) < 1e-12
        assert (win.label is not None) == f.accepted


# 7. top-3 labels follow the real model's class-index mapping
def test_top3_labels_follow_class_index_mapping_with_scripted_logits():
    row = [0.0, 3.0, 1.0]                                    # index order by score: 1 (beta), 2 (gamma), 0 (alpha)
    f = rec_for([row]).predict_frames([FRAME], [0.0])[0]
    assert [lab for lab, _ in f.top_3] == [LABELS[1], LABELS[2], LABELS[0]]


def test_real_model_top3_labels_match_logit_indices_and_training_bundle():
    require_real_model()
    rec, st = model_loader.load_recognizer(MODEL_DIR)
    assert st.available and len(rec.labels) == 44
    bundle = json.loads((BUNDLE_DIR / "class_labels.json").read_text(encoding="utf-8"))
    assert all(rec.labels[i] == name for name, i in bundle.items())             # index -> label order is the training order
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 255, (120, 160, 3), dtype=np.uint8) for _ in range(4)]
    q = rec.predict_frames(frames, [0.0, 0.25, 0.5, 0.75])
    for frame, rec_f in zip(frames, q):
        logits = np.asarray(rec._session.run(None, {"image": preprocess(frame)[None]})[0])[0].astype(np.float64)
        probs = softmax(logits)
        order = np.argsort(-probs, kind="stable")[:3]
        assert [lab for lab, _ in rec_f.top_3] == [rec.labels[i] for i in order]
        assert np.allclose([s for _, s in rec_f.top_3], probs[order], atol=1e-5)
        assert rec_f.top_prediction == rec.labels[int(np.argmax(logits))]


def preprocess(frame):
    return ir.preprocess_rgb(frame)


# 8. softmax exactly once
def test_scores_are_softmax_of_logits_applied_exactly_once():
    logits = [0.0, 1.0, 2.0]
    f = rec_for([logits]).predict_frames([FRAME], [0.0])[0]
    once = softmax(logits)
    twice = softmax(once)
    scores = np.array([s for _, s in f.top_3])
    assert np.allclose(scores, np.sort(once)[::-1], atol=1e-6)
    assert not np.allclose(scores, np.sort(twice)[::-1], atol=1e-3)             # a second softmax would flatten these
    assert abs(scores.sum() - 1.0) < 1e-6


def test_softmax_function_is_called_once_per_onnx_batch(monkeypatch=None):
    calls = []
    real = ir.softmax
    ir.softmax = lambda x: (calls.append(np.asarray(x).shape), real(x))[1]
    try:
        rec_for([STRONG_BETA, WEAK_ALPHA, STRONG_GAMMA]).predict_frames([FRAME] * 3, [0.0, 1.0, 2.0])
    finally:
        ir.softmax = real
    assert calls == [(3, 3)]                                                     # one call, on raw logits of the whole batch


def test_already_normalized_input_is_not_renormalized_by_the_threshold_gate():
    """Accepted/rejected is decided from the one-time softmax score, equal to what the record reports."""
    row = [0.0, 1.0, 0.0]
    conf = float(softmax(row)[1])
    above = rec_for([row], min_confidence=conf - 1e-6).predict_frames([FRAME], [0.0])[0]
    below = rec_for([row], min_confidence=conf + 1e-6).predict_frames([FRAME], [0.0])[0]
    assert above.status == "accepted" and below.status == "low_confidence"
    assert above.top_confidence == below.top_confidence


# record contract, raw runs, fallback and non-regression
def test_frame_record_has_exactly_the_documented_fields_and_json_serializes():
    d = rec_for([WEAK_ALPHA]).predict_frames([FRAME], [0.0])[0].to_dict()
    required = {"frame_index", "timestamp_seconds", "top_prediction", "top_confidence", "top_3_predictions",
                "accepted", "status", "rejection_reason"}
    assert required <= set(d) and set(d) - required == {"accepted_label", "detail"}
    assert set(d["top_3_predictions"][0]) == {"label", "score"}
    json.dumps(d)


def test_raw_runs_merge_only_identical_consecutive_guesses_of_the_same_status():
    mk = lambda i, status, label, conf: FramePrediction(i, i * 0.25, status, label, conf)   # noqa: E731
    frames = [mk(0, "accepted", "team", 0.9), mk(1, "accepted", "team", 0.7), mk(2, "low_confidence", "team", 0.4),
              mk(3, "accepted", "team", 0.8), FramePrediction(4, 1.0, "unreadable"), mk(5, "low_confidence", "open", 0.5),
              mk(6, "low_confidence", "open", 0.3)]
    runs = build_raw_runs(frames)
    assert [(r["label"], r["status"], r["frame_count"]) for r in runs] == [
        ("team", "accepted", 2), ("team", "low_confidence", 1), ("team", "accepted", 1),
        (None, "unreadable", 1), ("open", "low_confidence", 2)]
    assert runs[0]["start_frame"] == 0 and runs[0]["end_frame"] == 1 and abs(runs[0]["mean_confidence"] - 0.8) < 1e-9
    assert runs[3]["mean_confidence"] is None and runs[4]["max_confidence"] == 0.5
    assert [r["start_frame"] for r in runs] == sorted(r["start_frame"] for r in runs)


def test_window_only_recognizers_still_get_a_frame_queue_via_fallback():
    fake = FakeRecognizer([("where", 0.9), (None, 0.3), (None, 0.0, "invalid_frame")])
    body = analyze_frames(fake, [FRAME] * 3, [0.0, 1.0, 2.0], RecordingMeta(3.0, 5000, "video/webm", 1.0))
    assert [f["status"] for f in body["frame_predictions"]] == ["accepted", "low_confidence", "unreadable"]
    assert body["tokens"] == ["where"] and body["summary"]["frames_unreadable"] == 1


def test_existing_response_fields_are_unchanged_by_the_queue():
    body = analyze_frames(rec_for([STRONG_BETA, WEAK_ALPHA]), [FRAME] * 2, [0.0, 1.0], RecordingMeta(2.0, 5000, "video/webm", 1.0))
    for key in ("outcome", "partial", "message", "text", "tokens", "segments", "windows", "summary", "scope"):
        assert key in body
    assert body["windows"][1]["top_label"] == "alpha" and body["windows"][1]["label"] is None
    assert decode_windows(rec_for([WEAK_ALPHA]).recognize_frames([FRAME], [0.0]), 0.6) == []


def test_real_model_queue_for_a_rejected_frame_keeps_raw_prediction():
    require_real_model()
    rec, _ = model_loader.load_recognizer(MODEL_DIR)
    q = rec.predict_frames([np.zeros((240, 320, 3), np.uint8)] * 40, [i * 0.25 for i in range(40)])   # > one batch
    assert len(q) == 40 and [f.frame_index for f in q] == list(range(40))
    for f in q:
        assert f.status in ("accepted", "low_confidence") and f.top_prediction in rec.labels
        assert len(f.top_3) == 3 and f.top_3[0] == (f.top_prediction, f.top_confidence)
        assert (f.status == "accepted") == (f.top_confidence >= rec.min_confidence)
