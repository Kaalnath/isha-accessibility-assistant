#!/usr/bin/env python3
"""Evaluate the trained model on the held-out test split and write real metrics.

    python training/04_evaluate.py --min-confidence 0.6 [--negatives other.npz]

Writes training/artifacts/evaluation.json and confusion_matrix.csv. Nothing here is
hard-coded: every number comes from running the model on the saved test split.
``--negatives`` takes an .npz with an ``X`` array of landmark vectors from NON-sign
hand poses to estimate the false-accept rate; without it that metric is reported as
"not evaluated".
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

import common


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-confidence", type=float, default=0.6)
    ap.add_argument("--negatives", help=".npz with X of non-sign landmark vectors")
    args = ap.parse_args(argv)

    import torch
    if not (common.CHECKPOINT.is_file() and common.SPLIT_JSON.is_file()):
        print("error: run 03_train.py first", file=sys.stderr)
        return 2
    ck = torch.load(common.CHECKPOINT, map_location="cpu")
    classes = ck["classes"]
    model = common.build_mlp(ck["n_in"], len(classes))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    d = np.load(common.LANDMARKS_NPZ, allow_pickle=False)
    te = json.loads(common.SPLIT_JSON.read_text())["test"]
    X, y = torch.tensor(d["X"][te]), d["y"][te]
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)

    n_cls = len(classes)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per_class = []
    for i, name in enumerate(classes):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class.append({"class": name, "support": int(cm[i].sum()), "precision": round(float(prec), 4),
                          "recall": round(float(rec), 4), "f1": round(float(f1), 4)})

    accepted = conf >= args.min_confidence
    report = {
        "test_samples": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(np.mean([c["f1"] for c in per_class])), 4),
        "min_confidence": args.min_confidence,
        "accepted_fraction": round(float(accepted.mean()), 4),
        "accuracy_on_accepted": round(float((pred[accepted] == y[accepted]).mean()), 4) if accepted.any() else None,
        "false_accept_rate_on_negatives": "not evaluated",
        "per_class": per_class,
        "caveats": [
            "Test set is small (a handful of samples per class); per-class numbers are noisy.",
            "Random split of one dataset: optimistic for new signers, cameras and lighting.",
            "Static hand-shape classification only; says nothing about motion-based signs.",
        ],
    }
    if args.negatives:
        neg = torch.tensor(np.load(args.negatives, allow_pickle=False)["X"])
        with torch.no_grad():
            nconf = torch.softmax(model(neg), dim=1).max(1).values.numpy()
        report["false_accept_rate_on_negatives"] = round(float((nconf >= args.min_confidence).mean()), 4)
        report["negative_samples"] = int(len(nconf))

    common.EVAL_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (common.ARTIFACTS / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + classes)
        for name, row in zip(classes, cm):
            w.writerow([name] + row.tolist())
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_class", "caveats")}, indent=2))
    print(f"Wrote {common.EVAL_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
