"""Tests for POST /api/sign/analyze (post-recording analysis)."""
import io
import json
import os
from unittest import mock

from helpers import (FakeRecognizer, LOADED, analyze_form, jpeg_bytes, make_client, post_analyze,
                     recording_meta)

COLORS = [(10, 10, 10), (60, 60, 60), (110, 110, 110), (160, 160, 160)]


# ---------------- missing model ----------------
def test_missing_model_reports_unavailable_with_reason_and_no_prediction():
    r = post_analyze(make_client())
    body = r.get_json()
    assert r.status_code == 503
    assert body["error"] == "model_unavailable"
    assert body["message"] == "Sign recognition model not available"
    assert body["detail"]["reason"] == "model_missing" and "isha_sign.onnx" in body["detail"]["message"]
    for forbidden in ("text", "tokens", "segments", "windows", "outcome"):
        assert forbidden not in body


def test_validation_happens_before_the_model_check():
    r = post_analyze(make_client(), recording=recording_meta(duration_seconds=0.1))
    assert r.status_code == 400 and r.get_json()["error"] == "recording_too_short"


# ---------------- recording metadata validation ----------------
def test_recording_metadata_rejections():
    cases = [
        ({"size_bytes": 0}, "recording_empty", 400),
        ({"size_bytes": 10}, "recording_empty", 400),
        ({"size_bytes": 300 * 1024 * 1024}, "recording_too_large", 413),
        ({"duration_seconds": 0.1}, "recording_too_short", 400),
        ({"duration_seconds": 100}, "recording_too_long", 400),
        ({"mime_type": "video/avi"}, "unsupported_recording_format", 400),
        ({"mime_type": ""}, "invalid_recording_metadata", 400),
        ({"frame_interval_seconds": 0}, "invalid_frame_interval", 400),
        ({"frame_interval_seconds": 10}, "invalid_frame_interval", 400),
        ({"duration_seconds": "long"}, "invalid_recording_metadata", 400),
        ({"duration_seconds": True}, "invalid_recording_metadata", 400),
    ]
    client = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3))
    for override, code, http in cases:
        r = post_analyze(client, recording=recording_meta(**override))
        assert (r.status_code, r.get_json()["error"]) == (http, code), override


def test_recording_metadata_malformed_json_and_nan():
    client = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3))
    for raw in ("not json", "[1, 2]", '{"duration_seconds": NaN, "size_bytes": 5000, "mime_type": "video/webm", '
                                       '"frame_interval_seconds": 1}'):
        r = post_analyze(client, recording=raw)
        assert r.status_code == 400 and r.get_json()["error"] == "invalid_recording_metadata", raw


def test_missing_recording_metadata_is_rejected():
    data = analyze_form()
    del data["recording"]
    r = make_client().post("/api/sign/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_recording_metadata"


def test_mp4_and_codec_suffix_are_accepted():
    client = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3))
    for mime in ("video/mp4", "video/webm;codecs=vp8", "VIDEO/WEBM"):
        assert post_analyze(client, recording=recording_meta(mime_type=mime)).status_code == 200, mime


# ---------------- frames and timestamps ----------------
def test_empty_frame_list_is_rejected():
    data = {"timestamps": "[]", "recording": recording_meta()}
    r = make_client().post("/api/sign/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "no_frames"


def test_timestamps_are_required_and_must_match_frames():
    client = make_client()
    data = analyze_form()
    del data["timestamps"]
    r = client.post("/api/sign/analyze", data=data, content_type="multipart/form-data")
    assert r.get_json()["error"] == "invalid_timestamps"
    for bad in ("nope", "[0]", "[0, -1]", '["a","b"]'):
        r = client.post("/api/sign/analyze", data={**analyze_form(), "timestamps": bad},
                        content_type="multipart/form-data")
        assert r.status_code == 400 and r.get_json()["error"] == "invalid_timestamps", bad


def test_out_of_order_and_duplicate_timestamps_are_rejected():
    client = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3))
    for ts in ([1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 2.0, 1.0]):
        r = post_analyze(client, colors=COLORS[:len(ts)], timestamps=ts)
        assert r.status_code == 400 and r.get_json()["error"] == "timestamps_not_chronological", ts


def test_timestamps_beyond_recording_duration_are_rejected():
    client = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3))
    r = post_analyze(client, colors=COLORS[:2], timestamps=[0.0, 9.0], recording=recording_meta(duration_seconds=3.0))
    assert r.status_code == 400 and r.get_json()["error"] == "timestamp_out_of_range"


def test_corrupt_frame_in_the_middle_names_its_index():
    data = analyze_form(colors=COLORS[:3])
    data["frames"][1] = (io.BytesIO(b"\xff\xd8\xff" + b"junk" * 20), "bad.jpg")
    r = make_client(recognizer=FakeRecognizer([("where", 0.9)] * 3)).post(
        "/api/sign/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_frame" and "frame 1" in r.get_json()["message"]


def test_too_many_frames_and_oversized_frame():
    r = post_analyze(make_client(MAX_FRAMES=2), colors=COLORS[:3])
    assert r.get_json()["error"] == "too_many_frames"
    r = post_analyze(make_client(MAX_FRAME_BYTES=50), colors=COLORS[:2])
    assert r.status_code == 413 and r.get_json()["error"] == "frame_too_large"


def test_upload_larger_than_request_limit_is_413_json():
    big = io.BytesIO(jpeg_bytes(size=(600, 600)) + b"0" * 200_000)
    data = {**analyze_form(), "frames": [(big, "big.jpg")], "timestamps": "[0]"}
    r = make_client(MAX_CONTENT_LENGTH=1000).post("/api/sign/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 413 and r.get_json()["error"] == "payload_too_large"


# ---------------- success, ordering, aggregation (test double recognizer) ----------------
def test_frames_reach_the_recognizer_in_chronological_order_with_their_timestamps():
    fake = FakeRecognizer([("where", 0.9), ("where", 0.9), (None, 0.1), ("stop", 0.8)])
    r = post_analyze(make_client(recognizer=fake), colors=COLORS, timestamps=[0.0, 1.0, 2.0, 3.0])
    assert r.status_code == 200
    call = fake.calls[0]
    assert call["timestamps"] == [0.0, 1.0, 2.0, 3.0]
    reds = [c[0] for c in call["colors"]]
    assert reds == sorted(reds) and len(set(reds)) == 4          # uploaded order preserved (JPEG colours drift by a few levels)


def test_success_aggregates_segments_and_flags_partial():
    fake = FakeRecognizer([("where", 0.9), ("where", 0.7), (None, 0.1), ("stop", 0.8)])
    body = post_analyze(make_client(recognizer=fake), colors=COLORS, timestamps=[0.0, 1.0, 2.0, 3.0]).get_json()
    assert body["status"] == "ok" and body["outcome"] == "recognized" and body["partial"] is True
    assert body["tokens"] == ["where", "stop"] and body["text"] == "Where stop?"
    first, second = body["segments"]
    assert (first["label"], first["start"], first["end"], first["windows"]) == ("where", 0.0, 1.0, 2)
    assert first["mean_confidence"] == 0.8 and first["max_confidence"] == 0.9
    assert (second["label"], second["start"]) == ("stop", 3.0)
    assert [w["start"] for w in body["windows"]] == [0.0, 1.0, 2.0, 3.0]
    s = body["summary"]
    assert (s["frames_analyzed"], s["windows_recognized"], s["windows_low_confidence"]) == (4, 3, 1)
    assert s["median_frame_gap_seconds"] == 1.0 and s["requested_frame_interval_seconds"] == 1.0
    assert "not recognized" in body["message"]


def test_clean_recognition_is_not_partial_and_states_its_scope():
    fake = FakeRecognizer([("stop", 0.95), ("stop", 0.9)])
    body = post_analyze(make_client(recognizer=fake), colors=COLORS[:2]).get_json()
    assert body["outcome"] == "recognized" and body["partial"] is False and body["text"] == "Stop."
    assert body["scope"]["mode"] == "isolated_signs"
    assert body["scope"]["supported_signs"] == ["where", "stop"]
    assert "does not translate sentences" in body["scope"]["note"]


def test_low_confidence_outcome_has_no_text():
    fake = FakeRecognizer([(None, 0.2), (None, 0.3), ("where", 0.4)])
    body = post_analyze(make_client(recognizer=fake), colors=COLORS[:3]).get_json()
    assert body["outcome"] == "low_confidence"
    assert body["text"] == "" and body["tokens"] == [] and body["segments"] == []
    assert "unsupported" in body["message"]


def test_no_hands_outcome():
    fake = FakeRecognizer([(None, 0.0, "no_hand_detected"), (None, 0.0, "no_hand_detected")])
    body = post_analyze(make_client(recognizer=fake), colors=COLORS[:2]).get_json()
    assert body["outcome"] == "no_hands_detected" and body["text"] == ""
    assert body["summary"]["windows_no_hand"] == 2


def test_min_run_config_drops_unstable_single_window_signs():
    fake = FakeRecognizer([("where", 0.9), ("stop", 0.9), ("stop", 0.9)])
    body = post_analyze(make_client(recognizer=fake, MIN_RUN=2), colors=COLORS[:3]).get_json()
    assert body["tokens"] == ["stop"]


def test_inference_exception_is_a_safe_500():
    class Boom(FakeRecognizer):
        def recognize_frames(self, frames, timestamps):
            raise RuntimeError("secret internal detail")
    r = post_analyze(make_client(recognizer=Boom([])), colors=COLORS[:2])
    assert r.status_code == 500 and r.get_json()["error"] == "inference_failed"
    assert "secret internal detail" not in r.get_data(as_text=True)


# ---------------- status + configurable sampling ----------------
def test_status_lists_supported_signs_only_when_a_model_is_loaded():
    body = make_client(recognizer=FakeRecognizer([]), status=LOADED).get("/api/status").get_json()
    assert body["supported_signs"] == ["where", "stop"]
    assert body["limits"]["min_recording_seconds"] == 0.5 and body["limits"]["max_recording_seconds"] == 45.0


def test_sampling_interval_is_configurable_through_the_environment():
    from app.main import create_app
    from helpers import NO_MODEL
    def interval(value):
        with mock.patch.dict(os.environ, {"ISHA_FRAME_INTERVAL_SECONDS": value}):
            app = create_app(status=NO_MODEL)
        return app.test_client().get("/api/status").get_json()["limits"]["frame_interval_seconds"]
    assert interval("0.5") == 0.5
    assert interval("abc") == 1.0          # invalid -> safe default
    assert interval("99") == 1.0           # out of range -> safe default
