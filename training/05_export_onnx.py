#!/usr/bin/env python3
"""Export the evaluated model to models/isha_sign.onnx + models/labels.json.

    python training/05_export_onnx.py --min-confidence 0.6

Refuses to export unless 04_evaluate.py has produced evaluation.json (use --force to
override for experiments). After exporting, also place MediaPipe's hand_landmarker.task
in models/ and rebuild the image with WITH_LANDMARKS=true (see README).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import common
from app.inference.features import FEATURE_DIM, NORMALIZATION

QUESTION_WORDS = {"who", "what", "when", "where", "why", "which", "how", "whose"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-confidence", type=float, default=0.6)
    ap.add_argument("--out-dir", default=str(common.ROOT / "models"))
    ap.add_argument("--force", action="store_true", help="Export even without an evaluation report.")
    args = ap.parse_args(argv)

    import torch
    import onnxruntime as ort
    if not common.CHECKPOINT.is_file():
        print("error: run 03_train.py first", file=sys.stderr)
        return 2
    if not common.EVAL_JSON.is_file() and not args.force:
        print("error: no evaluation.json. Run 04_evaluate.py first (or pass --force for experiments).", file=sys.stderr)
        return 2

    ck = torch.load(common.CHECKPOINT, map_location="cpu")
    classes = ck["classes"]
    if ck["n_in"] != FEATURE_DIM:
        print(f"error: model expects {ck['n_in']} features, app expects {FEATURE_DIM}", file=sys.stderr)
        return 2
    model = common.build_mlp(ck["n_in"], len(classes))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    out = common.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "isha_sign.onnx"
    dummy = torch.zeros(1, FEATURE_DIM)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["landmarks"], output_names=["logits"],
                      dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)

    sample = np.random.default_rng(0).normal(size=(8, FEATURE_DIM)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.tensor(sample)).numpy()
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"landmarks": sample})[0]
    max_diff = float(np.abs(ref - got).max())
    if max_diff > 1e-4:
        print(f"error: ONNX output differs from PyTorch (max diff {max_diff})", file=sys.stderr)
        return 1

    display = {c: {"text": c, "type": "question" if c.split()[0].lower() in QUESTION_WORDS else "statement"}
               for c in classes}
    meta = {
        "schema_version": 1,
        "labels": classes,
        "input": {"type": "hand_landmarks", "feature_dim": FEATURE_DIM, "normalization": NORMALIZATION},
        "min_confidence": args.min_confidence,
        "display": display,
        "evaluation": json.loads(common.EVAL_JSON.read_text()) if common.EVAL_JSON.is_file() else None,
    }
    (out / "labels.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {onnx_path} (ONNX/PyTorch max diff {max_diff:.2e}) and labels.json with {len(classes)} labels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
