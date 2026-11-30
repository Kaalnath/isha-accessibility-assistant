"""Training-side entry point for the Phase 2 sequence features.

The implementation lives in ``app/inference/seq_features.py`` so the Docker image can use the exact same
code at inference time (``training/`` is excluded from the image). Run training scripts from the repo root.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.inference.seq_features import *  # noqa: F401,F403,E402
from app.inference.seq_features import (FEATURE_NAMES, Vocabulary, example_to_arrays, frame_features,  # noqa: F401,E402
                                         load_vocabulary)
