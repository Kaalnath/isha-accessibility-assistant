import io

from helpers import FakeRecognizer, frames_form, jpeg_bytes, make_client


def post_frames(client, **kw):
    return client.post("/api/sign/recognize", data=frames_form(**kw), content_type="multipart/form-data")


def test_missing_model_returns_503_and_no_prediction():
    r = post_frames(make_client())
    body = r.get_json()
    assert r.status_code == 503
    assert body["error"] == "model_unavailable"
    assert body["message"] == "Sign recognition model not available"
    assert "text" not in body and "tokens" not in body and "windows" not in body


def test_no_frames_is_400():
    r = make_client().post("/api/sign/recognize", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "no_frames"


def test_too_many_frames_is_400():
    r = post_frames(make_client(MAX_FRAMES=2), n=3)
    assert r.status_code == 400 and r.get_json()["error"] == "too_many_frames"


def test_non_image_upload_is_rejected():
    data = {"frames": [(io.BytesIO(b"this is not an image"), "x.jpg")]}
    r = make_client().post("/api/sign/recognize", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_frame"


def test_jpeg_header_with_garbage_body_is_rejected():
    data = {"frames": [(io.BytesIO(b"\xff\xd8\xff" + b"garbage" * 10), "x.jpg")]}
    r = make_client().post("/api/sign/recognize", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_frame"


def test_png_bytes_are_accepted_by_validation():
    data = {"frames": [(io.BytesIO(jpeg_bytes(fmt="PNG")), "x.png")]}
    r = make_client().post("/api/sign/recognize", data=data, content_type="multipart/form-data")
    assert r.status_code == 503          # passed validation, then honestly reports no model


def test_oversized_frame_is_413():
    r = post_frames(make_client(MAX_FRAME_BYTES=50), n=1)
    assert r.status_code == 413 and r.get_json()["error"] == "frame_too_large"


def test_bad_timestamps_rejected():
    for bad in ("not json", "[0]", "[0, -1]", '["a", "b"]'):
        r = post_frames(make_client(), n=2, timestamps=bad)
        assert r.status_code == 400 and r.get_json()["error"] == "invalid_timestamps", bad


def test_success_path_with_test_double_builds_text():
    fake = FakeRecognizer([("where", 0.95), ("where", 0.9), (None, 0.2), ("stop", 0.8)])
    r = post_frames(make_client(recognizer=fake), n=4, timestamps="[0, 0.75, 1.5, 2.25]")
    body = r.get_json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["tokens"] == ["where", "stop"]
    assert body["text"] == "Where stop?"
    assert len(body["windows"]) == 4
    assert body["windows"][2]["label"] is None


def test_low_confidence_everywhere_yields_empty_text():
    fake = FakeRecognizer([("where", 0.3), (None, 0.1)])
    body = post_frames(make_client(recognizer=fake), n=2).get_json()
    assert body["tokens"] == [] and body["text"] == ""


def test_inference_exception_returns_500_json():
    class Boom(FakeRecognizer):
        def recognize_frames(self, frames, timestamps):
            raise RuntimeError("kaboom")
    r = post_frames(make_client(recognizer=Boom([])), n=1)
    assert r.status_code == 500 and r.get_json()["error"] == "inference_failed"
    assert "kaboom" not in r.get_data(as_text=True)      # internals are not leaked


def test_decode_endpoint_builds_text_without_a_model():
    body = {"windows": [{"label": "how are you", "confidence": 0.9}, {"label": "how are you", "confidence": 0.8}]}
    r = make_client().post("/api/sign/decode", json=body)
    assert r.status_code == 200
    assert r.get_json() == {"tokens": ["how are you"], "text": "How are you?"}


def test_decode_endpoint_rejects_bad_bodies():
    c = make_client()
    assert c.post("/api/sign/decode", data="nope").status_code == 400
    assert c.post("/api/sign/decode", json={"windows": "x"}).status_code == 400
    assert c.post("/api/sign/decode", json={"windows": [{"label": 5}]}).status_code == 400
