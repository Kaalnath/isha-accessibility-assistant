"""Shared helpers for the training scripts (kept out of the web app)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))          # lets scripts import app.inference.features

ARTIFACTS = ROOT / "training" / "artifacts"
LANDMARKS_NPZ = ARTIFACTS / "landmarks.npz"
CHECKPOINT = ARTIFACTS / "model.pt"
SPLIT_JSON = ARTIFACTS / "split.json"
EVAL_JSON = ARTIFACTS / "evaluation.json"


def load_audit_module():
    """Import 01_audit_dataset.py (its name starts with a digit, so importlib is needed)."""
    spec = importlib.util.spec_from_file_location("isha_audit", Path(__file__).with_name("01_audit_dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["isha_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_mlp(n_in: int, n_classes: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, n_classes),
    )
