#!/usr/bin/env python3
"""Build models/labels.json (and copy isha_sign.onnx) from the Colab-trained image-model bundle.

    python training/06_build_runtime_labels.py training/artifacts/isha_trained_model_bundle

The label order is taken from the bundle's ``class_labels.json`` (name -> index) and checked to be
the contiguous range 0..N-1; it is never re-sorted or re-derived. ``min_confidence`` is a serving
choice that has NOT been tuned on held-out data; ``evaluation`` is copied verbatim from the bundle's
``test_report.json`` (nothing is recomputed).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DISPLAY = {"keepsmile": {"text": "keep smiling", "type": "statement"}}


def build_labels(bundle: Path, min_confidence: float) -> dict:
    mapping = json.loads((bundle / "class_labels.json").read_text(encoding="utf-8"))
    contract = json.loads((bundle / "preprocessing_contract.json").read_text(encoding="utf-8"))
    report = json.loads((bundle / "test_report.json").read_text(encoding="utf-8"))

    indices = sorted(mapping.values())
    if indices != list(range(len(mapping))):
        raise ValueError(f"class indices are not contiguous 0..{len(mapping) - 1}")
    labels = [None] * len(mapping)
    for name, idx in mapping.items():
        labels[idx] = name
    if labels != contract["class_names"]:
        raise ValueError("class_labels.json and preprocessing_contract.json disagree on class order")
    if contract["input_shape"][1:] != [3, 224, 224] or contract["color_format"] != "RGB":
        raise ValueError("unexpected input contract in the bundle")
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence must be in (0, 1]")

    support = sum(v["support"] for k, v in report["classification_report"].items()
                  if k not in ("macro avg", "weighted avg", "accuracy") and isinstance(v, dict))
    return {
        "schema_version": 2,
        "model": {"architecture": contract["architecture"], "file": "isha_sign.onnx",
                  "input_name": contract["input_name"], "output_name": contract["output_name"]},
        "labels": labels,
        "input": {
            "type": "rgb_image", "color_format": "RGB", "layout": "NCHW", "width": 224, "height": 224,
            "resize": {"height": 168, "width": 224, "keep_aspect_ratio": False, "interpolation": "bilinear (assumed)"},
            "pad": {"top": 28, "bottom": 28, "value": 0, "applied": "before normalization"},
            "scale": "0-1", "normalization": "imagenet",
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        },
        "output": "logits; softmax applied by the app",
        "min_confidence": min_confidence,
        "display": DISPLAY,
        "evaluation": {
            "source": "test_report.json from the Colab training bundle (not recomputed here)",
            "test_accuracy": report["test_accuracy"], "test_macro_f1": report["test_macro_f1"],
            "test_loss": report["test_loss"], "test_samples": int(support),
            "caveat": "Held-out accuracy on the training dataset's own test split; says nothing "
                      "about webcam footage, other signers, backgrounds or lighting.",
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--min-confidence", type=float, default=0.6)
    args = ap.parse_args(argv)
    try:
        labels = build_labels(args.bundle, args.min_confidence)
    except (OSError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.bundle / "isha_sign.onnx", args.out_dir / "isha_sign.onnx")
    (args.out_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out_dir / 'isha_sign.onnx'} and labels.json ({len(labels['labels'])} labels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
