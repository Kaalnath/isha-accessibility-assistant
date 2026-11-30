"""Shared test helpers (plain functions so tests work with pytest or a bare runner)."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from app.inference.decoder import WindowPrediction  # noqa: E402
from app.inference.model_loader import ModelStatus  # noqa: E402
from app.main import create_app  # noqa: E402

NO_MODEL = ModelStatus(False, "model_missing", "Sign recognition model not available. No trained model file (isha_sign.onnx) was found.")
LOADED = ModelStatus(True, None, "Sign recognition model loaded.", 3)


def jpeg_bytes(color=(120, 80, 40), size=(32, 24), fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


def make_client(recognizer=None, status=None, **config):
    status = status or (LOADED if recognizer else NO_MODEL)
    app = create_app(test_config={"TESTING": True, **config}, recognizer=recognizer, status=status)
    return app.test_client()


class FakeRecognizer:
    """TEST DOUBLE ONLY: returns scripted predictions to exercise the API's success path.
    It is never used by the application itself.

    ``script`` items are ``(label, confidence)`` or ``(label, confidence, reason)``. It also
    records every call so tests can assert frame order and timestamps."""
    labels = ["where", "stop"]
    min_confidence = 0.6
    display = {}
    window_size = 1

    def __init__(self, script):
        self.script = script
        self.calls = []

    def recognize_frames(self, frames, timestamps):
        self.calls.append({"colors": [tuple(int(v) for v in f.reshape(-1, 3)[0]) for f in frames],
                           "timestamps": list(timestamps)})
        out = []
        for i, item in enumerate(self.script[:len(frames)]):
            label, conf = item[0], item[1]
            reason = item[2] if len(item) > 2 else (None if label else "low_confidence")
            out.append(WindowPrediction(timestamps[i], timestamps[i], label, conf, reason))
        return out


def frames_form(n=2, **extra):
    from io import BytesIO
    data = {"frames": [(BytesIO(jpeg_bytes()), f"f{i}.jpg") for i in range(n)]}
    data.update(extra)
    return data


def recording_meta(**override):
    import json
    meta = {"duration_seconds": 3.0, "size_bytes": 50_000, "mime_type": "video/webm;codecs=vp9",
            "frame_interval_seconds": 1.0}
    meta.update(override)
    return json.dumps(meta)


def analyze_form(colors=((10, 10, 10), (20, 20, 20)), timestamps=None, recording=None):
    """Multipart data for /api/sign/analyze with one distinctly coloured frame per entry."""
    import json
    from io import BytesIO
    timestamps = [float(i) for i in range(len(colors))] if timestamps is None else timestamps
    data = {"frames": [(BytesIO(jpeg_bytes(color=c)), f"f{i}.jpg") for i, c in enumerate(colors)],
            "timestamps": json.dumps(timestamps)}
    data["recording"] = recording_meta() if recording is None else recording
    return data


def post_analyze(client, **kw):
    return client.post("/api/sign/analyze", data=analyze_form(**kw), content_type="multipart/form-data")


# ---------------- real image-model fixtures (tests skip when these are not present) ----------------
MODEL_DIR = ROOT / "models"
BUNDLE_DIR = ROOT / "training" / "artifacts" / "isha_trained_model_bundle"


def skip(reason):
    import unittest
    raise unittest.SkipTest(reason)


def require_real_model():
    if not (MODEL_DIR / "isha_sign.onnx").is_file() or not (MODEL_DIR / "labels.json").is_file():
        skip("models/isha_sign.onnx and models/labels.json are not present")


def find_dataset_image():
    """A real dataset image for end-to-end inference, as ``(path, expected_label)`` or ``None``.

    Either ``ISHA_TEST_IMAGE=<file>`` with ``ISHA_TEST_IMAGE_LABEL=<label>``, or an image at
    ``tests/fixtures/real_sign/<label>/<anything>.jpg|png`` (label = the folder name)."""
    import os
    env = os.environ.get("ISHA_TEST_IMAGE")
    if env and Path(env).is_file():
        return Path(env), os.environ.get("ISHA_TEST_IMAGE_LABEL")
    root = ROOT / "tests" / "fixtures" / "real_sign"
    if root.is_dir():
        for p in sorted(root.glob("*/*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                return p, p.parent.name
    return None
