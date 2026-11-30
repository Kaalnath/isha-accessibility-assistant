#!/usr/bin/env python3
"""Check the inference path on one real image: app path vs. direct ONNX inference.

    python training/07_check_image.py <image.jpg|png> [--expect home] [--mirror]
                                      [--model-dir models] [--bundle-dir training/artifacts/isha_trained_model_bundle]

Use it on (a) a held-out dataset image and (b) a frame saved from the webcam, and compare. The two
only mean different things: a dataset image shows the model + preprocessing work; a webcam frame
shows whether live footage looks like the training data to the model.

Three independent paths are run on the SAME file and must agree:

1. direct   -- onnxruntime on a tensor built here from the preprocessing contract, written
               independently of ``app/`` (PIL resize 224w x 168h, 28 px black pad top/bottom,
               /255, ImageNet mean/std, NCHW, softmax).
2. app      -- the application's own ``OnnxImageRecognizer`` loaded through ``load_recognizer``.
3. http     -- the file's bytes POSTed to ``/api/sign/analyze`` in a Flask test client
               (JPEG/PNG only), i.e. the real decode -> preprocess -> ONNX -> gate path.

It also prints the image size / EXIF orientation (neither the app nor a plain PIL training loader
applies EXIF rotation), the top-5 classes, and whether the 0.6 gate accepts or rejects the frame.
Exit code: 0 = paths agree (and --expect matched, if given), 1 = disagreement or wrong label, 2 = bad input.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float64)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float64)
TOL = 1e-4          # max allowed |probability difference| between paths (float32 noise is ~1e-6)


def direct_probs(session, rgb: np.ndarray) -> np.ndarray:
    """Independent implementation of the preprocessing contract + softmax."""
    im = Image.fromarray(rgb).resize((224, 168), Image.BILINEAR)          # (width, height)
    canvas = Image.new("RGB", (224, 224), (0, 0, 0))
    canvas.paste(im, (0, 28))
    x = ((np.asarray(canvas, dtype=np.float64) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0].astype(np.float64)
    e = np.exp(logits - logits.max())
    return e / e.sum()


def app_probs(recognizer, rgb: np.ndarray) -> np.ndarray:
    """The app's own preprocessing + session, bypassing only the argmax/threshold step."""
    from app.inference.image_recognizer import preprocess_rgb, softmax
    x = preprocess_rgb(rgb)[None]
    return softmax(np.asarray(recognizer._session.run(None, {recognizer._input_name: x})[0], dtype=np.float64))[0]


def http_window(model_dir: Path, data: bytes, name: str) -> dict | None:
    if not (data.startswith(b"\xff\xd8\xff") or data.startswith(b"\x89PNG")):
        return None
    from app.main import create_app
    client = create_app(test_config={"TESTING": True, "MODEL_DIR": str(model_dir)}).test_client()
    meta = {"duration_seconds": 1.0, "size_bytes": 50_000, "mime_type": "video/webm", "frame_interval_seconds": 1.0}
    resp = client.post("/api/sign/analyze", content_type="multipart/form-data",
                       data={"frames": (io.BytesIO(data), name), "timestamps": "[0.0]", "recording": json.dumps(meta)})
    body = resp.get_json()
    if resp.status_code != 200:
        raise RuntimeError(f"/api/sign/analyze answered {resp.status_code}: {body}")
    return body["windows"][0]


def top(probs: np.ndarray, labels: list[str], k: int = 5):
    order = np.argsort(-probs, kind="stable")[:k]
    return [(labels[i], float(probs[i])) for i in order]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--expect", help="the label this image should be classified as")
    ap.add_argument("--mirror", action="store_true", help="also classify the horizontally flipped image")
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--bundle-dir", default=str(ROOT / "training" / "artifacts" / "isha_trained_model_bundle"))
    args = ap.parse_args(argv)

    path, model_dir = Path(args.image), Path(args.model_dir)
    if not path.is_file():
        print(f"error: image not found: {path}", file=sys.stderr)
        return 2
    from app.inference.model_loader import load_recognizer
    rec, status = load_recognizer(model_dir)
    if rec is None:
        print(f"error: model not available: {status.message}", file=sys.stderr)
        return 2

    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as img:
        orientation = img.getexif().get(0x0112)
        size = img.size
        rgb = np.asarray(img.convert("RGB"))
    print(f"image: {path.name}  {size[0]}x{size[1]} (w x h), aspect {size[0] / size[1]:.2f}, EXIF orientation: {orientation or 'none'}")
    if orientation not in (None, 1):
        print("  note: EXIF rotation is NOT applied by the app (nor by a plain PIL loader); the model sees the stored pixels.")
    labels = rec.labels
    print(f"model: {status.labels_count} labels, minimum confidence {rec.min_confidence:.2f}")

    p_direct = direct_probs(rec._session, rgb)
    p_app = app_probs(rec, rgb)
    diff = float(np.abs(p_direct - p_app).max())
    print(f"\ndirect vs app: max |probability difference| = {diff:.2e}  ({'AGREE' if diff <= TOL else 'DISAGREE'})")

    win = http_window(model_dir, data, path.name)
    ok = diff <= TOL
    if win is None:
        print("http: skipped (not a JPEG/PNG file)")
    else:
        d_http = abs(win["confidence"] - float(p_app.max()))
        same_top = win["top_label"] == labels[int(np.argmax(p_app))]
        print(f"http  vs app: top_label {win['top_label']!r}, confidence {win['confidence']:.4f}, "
              f"|diff| {d_http:.2e}  ({'AGREE' if same_top and d_http <= TOL else 'DISAGREE'})")
        ok = ok and same_top and d_http <= TOL

    print("\ntop-5 (app path):")
    for lab, p in top(p_app, labels):
        print(f"  {lab:<16s} {p * 100:5.1f}%")
    best_label, best = top(p_app, labels, 1)[0]
    decision = "ACCEPTED" if best >= rec.min_confidence else "REJECTED (below minimum confidence)"
    print(f"\ntop class: {best_label} at {best * 100:.1f}%  ->  {decision}")

    if args.mirror:
        p_m = app_probs(rec, np.ascontiguousarray(rgb[:, ::-1]))
        m_label, m_conf = top(p_m, labels, 1)[0]
        print(f"mirrored image: top class {m_label} at {m_conf * 100:.1f}%  "
              f"({'ACCEPTED' if m_conf >= rec.min_confidence else 'REJECTED'})")

    if args.expect:
        hit = best_label == args.expect
        print(f"expected {args.expect!r}: {'MATCH' if hit else 'MISMATCH'}"
              + ("" if hit or args.expect in labels else "  (that label is not one of the model's classes)"))
        if args.expect in labels:
            print(f"  probability of {args.expect!r}: {p_app[labels.index(args.expect)] * 100:.1f}%")
        ok = ok and hit

    bundle = Path(args.bundle_dir) / "class_labels.json"
    if bundle.is_file():
        mapping = json.loads(bundle.read_text(encoding="utf-8"))
        agree = all(labels[i] == n for n, i in mapping.items())
        print(f"labels vs training bundle class_labels.json: {'identical order' if agree else 'MISMATCH'}")
        ok = ok and agree
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
