#!/usr/bin/env python3
"""Extract hand-landmark vectors from the dataset (ZIP, nested ZIP or folder).

    python training/02_extract_landmarks.py "<dataset.zip or folder>" --hand-model path/to/hand_landmarker.task

Download ``hand_landmarker.task`` yourself from the MediaPipe model page (it is not
bundled). Images where no hand is detected are dropped and counted. Exact duplicates
within a class are kept once; files duplicated across classes are dropped entirely.
Output: training/artifacts/landmarks.npz and landmarks_report.json (real counts only).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

import common
from app.inference.features import FEATURE_DIM, NORMALIZATION, hands_to_vector
from app.inference.landmarks import MediaPipeHandExtractor

MAX_SIDE = 1024


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--hand-model", required=True, help="Path to MediaPipe hand_landmarker.task")
    args = ap.parse_args(argv)

    audit = common.load_audit_module()
    source = Path(args.source)
    if not source.exists() or not Path(args.hand_model).is_file():
        print("error: dataset path or --hand-model file not found", file=sys.stderr)
        return 2
    extractor = MediaPipeHandExtractor(args.hand_model)

    walker = audit.Walker(audit.Limits())
    seen: dict[str, str] = {}                 # sha -> class
    conflicts: set[str] = set()
    records = []                              # (class, path, sha, vector)
    stats = Counter()
    no_hand = defaultdict(int)

    for entry in walker.walk(source):
        ext = PurePosixPath(entry.path.replace("\\", "/")).suffix.lower()
        if ext not in audit.IMAGE_EXTS:
            continue
        data = entry.read()
        sha = hashlib.sha256(data).hexdigest()
        cls = audit.class_of(entry.path)
        stats["images_seen"] += 1
        if sha in seen:
            if seen[sha] != cls:
                conflicts.add(sha)
            stats["exact_duplicates_dropped"] += 1
            continue
        seen[sha] = cls
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                im.thumbnail((MAX_SIDE, MAX_SIDE))
                rgb = np.asarray(im)
        except Exception:
            stats["unreadable"] += 1
            continue
        vec = hands_to_vector(extractor.extract(rgb))
        if vec is None:
            stats["no_hand_detected"] += 1
            no_hand[cls] += 1
            continue
        records.append((cls, entry.path, sha, vec))

    records = [r for r in records if r[2] not in conflicts]
    stats["cross_class_conflicts_dropped"] = len(conflicts)
    if not records:
        print("error: no usable samples (no hands detected?)", file=sys.stderr)
        return 1

    classes = sorted({r[0] for r in records})
    index = {c: i for i, c in enumerate(classes)}
    common.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(common.LANDMARKS_NPZ,
                        X=np.stack([r[3] for r in records]).astype(np.float32),
                        y=np.array([index[r[0]] for r in records], dtype=np.int64),
                        classes=np.array(classes), sha=np.array([r[2] for r in records]),
                        paths=np.array([r[1] for r in records]))
    per_class = Counter(r[0] for r in records)
    report = {"feature_dim": FEATURE_DIM, "normalization": NORMALIZATION, "stats": dict(stats),
              "samples_kept": len(records), "classes": len(classes),
              "per_class_kept": dict(per_class), "per_class_no_hand": dict(no_hand)}
    (common.ARTIFACTS / "landmarks_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["stats"], indent=2))
    print(f"Kept {len(records)} samples across {len(classes)} classes -> {common.LANDMARKS_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
