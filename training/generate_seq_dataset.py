#!/usr/bin/env python3
"""Isha Phase 2A: deterministic synthetic continuous-sign sequence dataset generator.

Produces (noisy frame-prediction stream, clean intended sign sequence) pairs for
developing and evaluating Phase 2 sequence correction / retrieval.

IMPORTANT HONESTY NOTES
-----------------------
* Everything here is SYNTHETIC. Frame confidences, top-3 lists, confusions and
  transition errors are sampled from configurable distributions. They are NOT real
  model probabilities, NOT real camera observations, and NOT validated against
  elderly (or any real) signers. Results on this data say nothing about real-world
  accuracy.
* The Phase 1 model is an image classifier (MobileNetV3-Small ONNX, input
  [N,3,224,224], 44 classes). This generator never runs it, never loads landmarks,
  and never touches its preprocessing or confidence threshold. ``accept_threshold``
  below is a *synthetic-stream* parameter only.
* Unless an empirical confusion matrix is supplied, confusions come from a
  synthetic, UNVALIDATED matrix (not physics-based, not empirically measured).

OUTPUT STRUCTURE (default ``data/processed/``)
---------------------------------------------
    isha_seq_train.jsonl        train split   (one JSON example per line)
    isha_seq_val.jsonl          validation split
    isha_seq_test.jsonl         test split
    isha_seq_fixtures.jsonl     hand-authored regression fixtures (exact streams)
    isha_seq_confusion.json     confusion matrix used (status: synthetic_unvalidated | provided)
    isha_seq_manifest.json      config, vocabulary, hashes, counts, fingerprint
    isha_seq_audit.json / .md   audit report
If any of these already exist the run writes to a new ``isha_seq_vN`` subdirectory
instead of overwriting (pass --overwrite to replace explicitly).

EXAMPLE SCHEMA (one JSON object per line)
-----------------------------------------
    sample_id, split, clean_sequence, raw_frame_stream, raw_tokens,
    timestamps_seconds, confidence_scores, top3_predictions, noise_events,
    generation_seed, scenario_type                      (required by the spec)
    dataset_seed, template_id, clean_sequence_id, timing_profile,
    confidence_source ("synthetic"), example_origin, schema_version,
    sign_alignment, oracle_frame_alignment, diagnostics (extras)

``raw_frame_stream[i]`` = {timestamp, prediction, confidence, accepted
[, diagnostic_guess{label,confidence}]}. When accepted is false, ``prediction`` is
always ``{nothing is predicted}``; the best guess (if any) lives ONLY in
``diagnostic_guess`` and never enters ``raw_tokens``.

``sign_alignment`` / ``oracle_frame_alignment`` / ``diagnostics`` are ORACLE
metadata (they reveal the generator's ground truth) for evaluation and analysis;
a correction model must not take them as input.

Stdlib only. No model, dataset or network access required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

GENERATOR_VERSION = "1.0.0"
SCHEMA_VERSION = "isha_seq_v1"
REJECT_TOKEN = "{nothing is predicted}"
EXPECTED_NUM_LABELS = 44
MIN_SAMPLES_DEFAULT = 50_000
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_FILES = {"train": "isha_seq_train.jsonl", "validation": "isha_seq_val.jsonl",
               "test": "isha_seq_test.jsonl"}
FIXTURES_FILE = "isha_seq_fixtures.jsonl"
CONFUSION_FILE = "isha_seq_confusion.json"
MANIFEST_FILE = "isha_seq_manifest.json"
AUDIT_JSON_FILE = "isha_seq_audit.json"
AUDIT_MD_FILE = "isha_seq_audit.md"
OUTPUT_FILENAMES = tuple(SPLIT_FILES.values()) + (
    FIXTURES_FILE, CONFUSION_FILE, MANIFEST_FILE, AUDIT_JSON_FILE, AUDIT_MD_FILE)

EVENT_TYPES = (
    "repeated_prediction",             # A: one intended sign -> several accepted frames
    "missed_sign",                     # B: intended sign with no accepted correct frame
    "false_prediction",                # C: accepted wrong label (hold / inserted / pause / edge)
    "rejection_frame",                 # D: {nothing is predicted} outside transitions
    "transition_false_prediction",     # E: wrong accepted label inside a transition
    "transition_rejection",            # E: rejection inside a transition
    "transition_neighbor_prediction",  # E: transition frame predicting prev/next sign (not always noise)
    "unknown_sign",                    # G: unsupported-sign diagnostic (rejected frames, no model output)
    "pause",                           # informational: rest period between signs
)

# Heuristic grouping of "assistance / emergency" labels (only those present in the
# vocabulary are used). This is a generator convenience, NOT a clinical claim.
ASSISTANCE_LABELS = ("i need help", "please", "sick", "hungry", "thirsty",
                     "problem", "stop", "wait", "again", "careful")

# Arbitrary label combinations with plausible co-occurrence; NOT grammatical
# sentences and no sentence-level translation is implied. Entries with labels
# missing from the loaded vocabulary are skipped (and counted in the manifest).
HAND_PHRASES: Tuple[Tuple[str, ...], ...] = (
    ("good morning", "team"), ("good morning", "please", "join"),
    ("please", "open", "file"), ("please", "wait"), ("i need help", "please"),
    ("where", "seat"), ("please", "write", "answer"), ("open", "book"),
    ("this", "problem", "again"), ("meet", "together"), ("understand", "this"),
    ("stop", "please"), ("sick", "i need help"), ("hungry", "please"),
    ("thirsty", "please"), ("congratulations", "team"), ("good morning", "how are you"),
    ("careful", "stop"), ("questions", "please", "answer"), ("remember", "this", "file"),
    ("open", "email"), ("write", "email", "please"), ("agree", "together"),
    ("take", "break"), ("break", "please"), ("practice", "again"),
    ("attendance", "please"), ("happy birthday", "team"), ("change", "seat"),
    ("pass", "this", "file"), ("join", "chat"), ("shift", "change", "please"),
)

PROFILES: Dict[str, Dict[str, Any]] = {
    "normal": {"hold": (1, 4), "tr_delta": 0, "pause_mult": 1.0},
    "slow_hold": {"hold": (5, 12), "tr_delta": 1, "pause_mult": 1.0},
    "rapid": {"hold": (1, 2), "tr_delta": -1, "pause_mult": 0.2},
    "pause_heavy": {"hold": (1, 4), "tr_delta": 0, "pause_mult": 6.0},
}
DEFAULT_TIMING_WEIGHTS = {"normal": 0.55, "slow_hold": 0.15, "rapid": 0.15, "pause_heavy": 0.15}

CATEGORY_WEIGHTS = {"short": 0.22, "medium": 0.22, "long": 0.13, "consecutive_repeat": 0.14,
                    "nonconsecutive_repeat": 0.13, "emergency_repeat": 0.07}
MIN_TEMPLATES = 40


class ConfigError(ValueError):
    """Raised for malformed configuration, vocabulary, or confusion-matrix input."""


# ----------------------------------------------------------------------------
# Deterministic randomness (only Random.random() is relied upon)
# ----------------------------------------------------------------------------
def derive_seed_int(seed: int, *parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in (seed,) + parts).encode("utf-8")).digest()
    return int.from_bytes(h[:7], "big") >> 4  # 52 bits: exactly representable in JSON/JS doubles


def derive_rng(seed: int, *parts: Any) -> random.Random:
    return random.Random(derive_seed_int(seed, *parts))


def rint(rng: random.Random, a: int, b: int) -> int:
    return a + int(rng.random() * (b - a + 1))


def pick(rng: random.Random, seq: Sequence):
    return seq[int(rng.random() * len(seq))]


def shuffled(rng: random.Random, seq: Iterable) -> list:
    out = list(seq)
    for i in range(len(out) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def weighted_pick(rng: random.Random, items: Sequence[Tuple[Any, float]]):
    total = sum(w for _, w in items)
    r = rng.random() * total
    acc = 0.0
    for item, w in items:
        acc += w
        if r < acc:
            return item
    return items[-1][0]


def r4(x: float) -> float:
    return round(float(x), 4)


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class GenConfig:
    out_dir: str = "data/processed"
    labels_path: str = "models/labels.json"
    onnx_path: str = "models/isha_sign.onnx"
    confusion_path: Optional[str] = None
    num_samples: int = MIN_SAMPLES_DEFAULT
    min_samples: int = MIN_SAMPLES_DEFAULT
    seed: int = 42
    confusion_seed: int = 1234
    synthetic_confusion_diag: float = 0.85
    variants_per_template: int = 10
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    expected_num_labels: int = EXPECTED_NUM_LABELS
    # frame stream
    fps: float = 10.0
    timestamp_jitter: float = 0.15          # fraction of one frame period (< 0.5)
    accept_threshold: float = 0.50          # SYNTHETIC; unrelated to the Phase 1 threshold
    # noise rates
    hold_error_rate: float = 0.04           # per hold frame: accepted wrong label
    hold_reject_rate: float = 0.08          # per hold frame: rejected
    miss_rate: float = 0.04                 # per sign: no accepted correct prediction
    miss_reject_fraction: float = 0.5       # share of missed signs that are all-rejected
    false_insert_rate: float = 0.08         # per gap: 1-2 inserted wrong accepted frames
    confusion_fraction: float = 0.7         # share of wrong labels drawn from confusion matrix
    transition_frames: int = 2              # base frames per sign boundary (profile adjusts)
    transition_error_rate: float = 0.15     # transition frame -> wrong accepted label
    transition_reject_rate: float = 0.45    # transition frame -> rejection
    pause_rate: float = 0.10                # per gap (profile multiplies)
    leading_reject_rate: float = 0.15
    trailing_reject_rate: float = 0.30
    unknown_rate: float = 0.03              # per example: unsupported-sign diagnostic block
    timing_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TIMING_WEIGHTS))
    # behaviour flags
    allow_small: bool = False
    overwrite: bool = False
    vocab_provisional: bool = False

    def validate(self) -> "GenConfig":
        def rate(name: str):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) \
                    or not 0.0 <= v <= 1.0:
                raise ConfigError(f"{name} must be a number in [0, 1], got {v!r}")
        for n in ("hold_error_rate", "hold_reject_rate", "miss_rate", "miss_reject_fraction",
                  "false_insert_rate", "confusion_fraction", "transition_error_rate",
                  "transition_reject_rate", "pause_rate", "leading_reject_rate",
                  "trailing_reject_rate", "unknown_rate"):
            rate(n)
        if self.hold_error_rate + self.hold_reject_rate > 1.0:
            raise ConfigError("hold_error_rate + hold_reject_rate must be <= 1")
        if self.transition_error_rate + self.transition_reject_rate > 1.0:
            raise ConfigError("transition_error_rate + transition_reject_rate must be <= 1")
        for n in ("num_samples", "min_samples", "variants_per_template", "transition_frames",
                  "expected_num_labels"):
            v = getattr(self, n)
            if not isinstance(v, int) or isinstance(v, bool):
                raise ConfigError(f"{n} must be an integer, got {v!r}")
        if self.transition_frames < 0 or self.transition_frames > 20:
            raise ConfigError("transition_frames must be in [0, 20]")
        if self.variants_per_template < 1:
            raise ConfigError("variants_per_template must be >= 1")
        if self.expected_num_labels < 2:
            raise ConfigError("expected_num_labels must be >= 2")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError("seed must be an integer")
        if not isinstance(self.confusion_seed, int) or isinstance(self.confusion_seed, bool):
            raise ConfigError("confusion_seed must be an integer")
        if not (isinstance(self.fps, (int, float)) and math.isfinite(self.fps) and 0 < self.fps <= 120):
            raise ConfigError("fps must be in (0, 120]")
        if not (isinstance(self.timestamp_jitter, (int, float)) and 0 <= self.timestamp_jitter < 0.45):
            raise ConfigError("timestamp_jitter must be in [0, 0.45)")
        if not (isinstance(self.accept_threshold, (int, float)) and 0.1 <= self.accept_threshold <= 0.95):
            raise ConfigError("accept_threshold must be in [0.1, 0.95]")
        if not (0.0 < self.synthetic_confusion_diag < 1.0):
            raise ConfigError("synthetic_confusion_diag must be in (0, 1)")
        sr = self.split_ratios
        if len(sr) != 3 or any((not isinstance(x, (int, float))) or x <= 0 for x in sr) \
                or abs(sum(sr) - 1.0) > 1e-6:
            raise ConfigError(f"split_ratios must be three positive numbers summing to 1, got {sr!r}")
        if not isinstance(self.timing_weights, dict) or not self.timing_weights \
                or any(k not in PROFILES for k in self.timing_weights) \
                or any((not isinstance(v, (int, float))) or v < 0 for v in self.timing_weights.values()) \
                or sum(self.timing_weights.values()) <= 0:
            raise ConfigError(f"timing_weights must map a subset of {sorted(PROFILES)} to weights >= 0 (sum > 0)")
        if self.num_samples < self.min_samples and not self.allow_small:
            raise ConfigError(f"num_samples={self.num_samples} is below the required minimum "
                              f"{self.min_samples}; pass allow_small / --allow-small for development runs")
        if self.num_samples < 1:
            raise ConfigError("num_samples must be >= 1")
        if math.ceil(self.num_samples / self.variants_per_template) < MIN_TEMPLATES:
            raise ConfigError(f"need at least {MIN_TEMPLATES} clean templates "
                              f"(num_samples / variants_per_template); got "
                              f"{math.ceil(self.num_samples / self.variants_per_template)}")
        return self

    def to_json(self) -> dict:
        d = asdict(self)
        d["split_ratios"] = list(self.split_ratios)
        return d


# ----------------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------------
def _labels_from_json(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("labels", "classes", "class_names"):
            if key in raw:
                return _labels_from_json(raw[key])
        keys = list(raw.keys())
        if keys and all(isinstance(k, str) and k.lstrip("-").isdigit() for k in keys):
            idx = sorted(int(k) for k in keys)
            if idx != list(range(len(idx))):
                raise ConfigError("labels.json index keys are not contiguous 0..N-1")
            return [raw[str(i)] for i in idx]
        vals = list(raw.values())
        if vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            if sorted(vals) != list(range(len(vals))):
                raise ConfigError("labels.json label->index values are not contiguous 0..N-1")
            out: List[Optional[str]] = [None] * len(vals)
            for lab, i in raw.items():
                out[i] = lab
            return out  # type: ignore[return-value]
    raise ConfigError("unsupported labels.json structure (expected list, {idx: label}, "
                      "{label: idx}, or an object holding a 'labels' list)")


def validate_labels(labels: Sequence[Any], expected: int = EXPECTED_NUM_LABELS) -> List[str]:
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ConfigError("vocabulary must be a non-empty list")
    if any(not isinstance(l, str) or l == "" for l in labels):
        raise ConfigError("vocabulary labels must be non-empty strings")
    if REJECT_TOKEN in labels:
        raise ConfigError(f"the rejection token {REJECT_TOKEN!r} must not be a supported label")
    if len(set(labels)) != len(labels):
        dups = sorted(k for k, v in Counter(labels).items() if v > 1)
        raise ConfigError(f"duplicate labels in vocabulary: {dups}")
    if len(labels) != expected:
        raise ConfigError(f"vocabulary has {len(labels)} labels, expected {expected}")
    return list(labels)


def load_labels(path: str, expected: int = EXPECTED_NUM_LABELS) -> List[str]:
    """Load labels in the file's own index order. Never sorted, merged or renamed."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"labels file not found: {p} (the generator will not guess a vocabulary)")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"labels file is not valid JSON: {e}") from e
    return validate_labels(_labels_from_json(raw), expected)


def inspect_onnx(path: str, n_labels: int) -> dict:
    """Best-effort ONNX contract check. Absent file or missing runtime is reported, not fatal.

    An ONNX graph exposes the class COUNT, not class NAMES, so index->name order can only be
    taken from labels.json; this check can only confirm the count (and the image input shape).
    """
    info: Dict[str, Any] = {"path": str(path), "status": "not_found",
                            "note": "ONNX exposes class count, not names; label order is taken "
                                    "from labels.json as authoritative"}
    p = Path(path)
    if not p.is_file():
        return info
    inputs = outputs = None
    try:
        import onnxruntime as ort  # type: ignore
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        inputs = [(i.name, list(i.shape)) for i in sess.get_inputs()]
        outputs = [(o.name, list(o.shape)) for o in sess.get_outputs()]
        info["backend"] = "onnxruntime"
    except ImportError:
        try:
            import onnx  # type: ignore
            m = onnx.load(str(p))
            def dims(v):
                return [d.dim_value if d.HasField("dim_value") else d.dim_param
                        for d in v.type.tensor_type.shape.dim]
            inputs = [(v.name, dims(v)) for v in m.graph.input]
            outputs = [(v.name, dims(v)) for v in m.graph.output]
            info["backend"] = "onnx"
        except ImportError:
            info["status"] = "present_but_no_onnx_runtime_available"
            return info
    except Exception as e:  # corrupt model etc.
        info["status"] = f"error: {type(e).__name__}: {e}"
        return info
    info.update(status="inspected", inputs=inputs, outputs=outputs)
    out_dim = outputs[0][1][-1] if outputs and outputs[0][1] else None
    info["output_dim"] = out_dim
    info["output_dim_matches_labels"] = (out_dim == n_labels) if isinstance(out_dim, int) else None
    if isinstance(out_dim, int) and out_dim != n_labels:
        raise ConfigError(f"ONNX output dimension {out_dim} != {n_labels} labels in labels.json")
    in_shape = inputs[0][1] if inputs else None
    info["input_matches_expected_image_contract"] = (
        bool(in_shape) and len(in_shape) == 4 and in_shape[1:] == [3, 224, 224])
    return info


# ----------------------------------------------------------------------------
# Confusion model
# ----------------------------------------------------------------------------
class ConfusionModel:
    def __init__(self, labels: Sequence[str], matrix: Sequence[Sequence[float]],
                 status: str, provenance: str):
        self.labels = list(labels)
        self.matrix = [list(r) for r in matrix]
        self.status = status
        self.provenance = provenance
        self._cum: Dict[str, Optional[List[Tuple[float, str]]]] = {}
        n = len(labels)
        for i, lab in enumerate(labels):
            row = [(matrix[i][j], labels[j]) for j in range(n) if j != i and matrix[i][j] > 0]
            tot = sum(p for p, _ in row)
            if tot <= 0:
                self._cum[lab] = None
                continue
            acc, cum = 0.0, []
            for p, l in row:
                acc += p / tot
                cum.append((acc, l))
            cum[-1] = (1.0, cum[-1][1])
            self._cum[lab] = cum

    def sample(self, rng: random.Random, label: str) -> Optional[str]:
        cum = self._cum.get(label)
        if not cum:
            return None
        r = rng.random()
        for c, l in cum:
            if r < c:
                return l
        return cum[-1][1]


def validate_confusion_matrix(labels: Sequence[str], matrix: Any, matrix_labels: Optional[Sequence[str]]):
    n = len(labels)
    if matrix_labels is None:
        raise ConfigError("confusion file must include a 'labels' list so label order can be verified")
    if list(matrix_labels) != list(labels):
        raise ConfigError("confusion matrix label order does not match the vocabulary order")
    if not isinstance(matrix, list) or len(matrix) != n or any(not isinstance(r, list) or len(r) != n for r in matrix):
        raise ConfigError(f"confusion matrix must be {n}x{n}")
    for i, row in enumerate(matrix):
        for v in row:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0 or v > 1:
                raise ConfigError(f"confusion matrix row {i} has a value outside [0, 1]")
        if abs(sum(row) - 1.0) > 1e-3:
            raise ConfigError(f"confusion matrix row {i} sums to {sum(row):.6f}, expected 1 (row-normalised probabilities)")


def load_confusion(path: str, labels: Sequence[str]) -> ConfusionModel:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"confusion file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"confusion file is not valid JSON: {e}") from e
    if not isinstance(raw, dict) or "matrix" not in raw:
        raise ConfigError("confusion file must be an object with 'labels' and 'matrix' (row = true class)")
    validate_confusion_matrix(labels, raw["matrix"], raw.get("labels"))
    prov = str(raw.get("source", "unspecified"))
    return ConfusionModel(labels, raw["matrix"], "provided_unverified_provenance",
                          f"user-supplied; declared source: {prov}. The generator cannot verify it came "
                          f"from held-out, labeled image-model predictions.")


def make_synthetic_confusion(labels: Sequence[str], seed: int, diag: float = 0.85,
                             n_confusers: int = 4, floor_fraction: float = 0.1) -> ConfusionModel:
    rng = derive_rng(seed, "synthetic-confusion")
    n = len(labels)
    off = 1.0 - diag
    matrix = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        chosen = shuffled(rng, others)[:min(n_confusers, len(others))]
        w = [0.2 + rng.random() for _ in chosen]
        sw = sum(w)
        row = [off * floor_fraction / len(others)] * n
        row[i] = diag
        for j, wj in zip(chosen, w):
            row[j] += off * (1 - floor_fraction) * wj / sw
        matrix.append([round(x, 8) for x in row])
    return ConfusionModel(labels, matrix, "synthetic_unvalidated",
                          "randomly generated with a fixed seed; neither empirically measured nor "
                          "physics-based; NOT validated against any real model behaviour")


# ----------------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------------
@dataclass
class Frame:
    kind: str                 # hold|transition|inserted|pause|leading|trailing|unknown
    sign_index: Optional[int]  # sign the frame belongs to (hold) or predicts (neighbor)
    boundary: Optional[int]    # boundary AFTER this sign index (transition/inserted/pause)
    truth: Optional[str]       # intended label (hold frames only)
    visible: Optional[str]     # accepted label, or None if rejected
    guess: Optional[str]       # best model guess (== visible when accepted); None if unavailable
    conf: float
    origin: Optional[str] = None  # confusion|random|neighbor|None
    top3: Optional[list] = None


def seq_id(clean: Sequence[str]) -> str:
    return hashlib.sha1(json.dumps(list(clean), ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _accepted_conf(rng, cfg: GenConfig, correct: bool) -> float:
    lo = math.ceil(cfg.accept_threshold * 1e4) / 1e4
    u = rng.random()
    return r4(max(lo, lo + ((0.995 if correct else 0.90) - lo) * (u ** 0.5 if correct else u ** 2)))


def _rejected_conf(rng, cfg: GenConfig) -> float:
    lo, hi = 0.02 * cfg.accept_threshold, math.floor(cfg.accept_threshold * 0.98 * 1e4) / 1e4
    return r4(lo + (hi - lo) * rng.random())


def _wrong_label(rng, cfg, conf: ConfusionModel, labels: Sequence[str], base: Optional[str],
                 avoid: Iterable[Optional[str]] = ()) -> Tuple[str, str]:
    avoid_set = {a for a in avoid if a is not None}
    if base is not None:
        avoid_set.add(base)
    for _ in range(8):
        if base is not None and rng.random() < cfg.confusion_fraction:
            c = conf.sample(rng, base)
            if c is not None and c not in avoid_set:
                return c, "confusion"
        c = pick(rng, labels)
        if c not in avoid_set:
            return c, "random"
    for c in labels:
        if c not in avoid_set:
            return c, "random"
    raise ConfigError("cannot draw a wrong label (vocabulary too small)")


def _top3(rng, cfg, conf: ConfusionModel, labels, top1: str, c1: float) -> list:
    def other(excl):
        l, _ = _wrong_label(rng, cfg, conf, labels, top1, avoid=excl)
        return l
    l2 = other(())
    l3 = other((l2,))
    c2 = c1 * (0.3 + 0.6 * rng.random())
    c3 = c2 * (0.3 + 0.6 * rng.random())
    room = max(0.0, 1.0 - c1)
    c2 = min(c2, room * 0.7)
    c3 = min(c3, max(0.0, room - c2) * 0.9, c2)
    return [[top1, r4(c1)], [l2, r4(c2)], [l3, r4(c3)]]


def derive_noise_events(clean: Sequence[str], frames: Sequence[Frame]) -> List[dict]:
    ev: List[dict] = []
    holds: Dict[int, List[int]] = defaultdict(list)
    for i, f in enumerate(frames):
        if f.kind == "hold":
            holds[f.sign_index].append(i)  # type: ignore[index]
    for k, lab in enumerate(clean):
        idxs = holds[k]
        correct = [i for i in idxs if frames[i].visible == lab]
        if len(correct) >= 2:
            ev.append({"type": "repeated_prediction", "sign_index": k, "label": lab,
                       "frame_indices": correct, "count": len(correct)})
        if not correct:
            wrong = [i for i in idxs if frames[i].visible is not None]
            mode = ("all_rejected" if not wrong else
                    "all_misclassified" if len(wrong) == len(idxs) else "mixed_rejected_and_misclassified")
            ev.append({"type": "missed_sign", "sign_index": k, "label": lab,
                       "frame_range": [idxs[0], idxs[-1] + 1], "mode": mode,
                       "wrong_labels": sorted({frames[i].visible for i in wrong})})
    run_kind, run_start = None, 0
    for i, f in enumerate(frames):
        if f.kind == "hold":
            if f.visible is None:
                ev.append({"type": "rejection_frame", "frame_index": i, "context": "hold",
                           "sign_index": f.sign_index, "best_guess": f.guess})
            elif f.visible != f.truth:
                ev.append({"type": "false_prediction", "frame_index": i, "context": "hold",
                           "sign_index": f.sign_index, "predicted": f.visible,
                           "expected": f.truth, "origin": f.origin})
        elif f.kind == "transition":
            if f.visible is None:
                ev.append({"type": "transition_rejection", "frame_index": i,
                           "boundary_after_sign_index": f.boundary, "best_guess": f.guess})
            elif f.origin == "neighbor":
                ev.append({"type": "transition_neighbor_prediction", "frame_index": i,
                           "boundary_after_sign_index": f.boundary, "predicted": f.visible,
                           "neighbor_sign_index": f.sign_index})
            else:
                ev.append({"type": "transition_false_prediction", "frame_index": i,
                           "boundary_after_sign_index": f.boundary, "predicted": f.visible,
                           "origin": f.origin})
        elif f.kind in ("inserted", "pause", "leading", "trailing"):
            if f.visible is None:
                ev.append({"type": "rejection_frame", "frame_index": i, "context": f.kind,
                           "best_guess": f.guess})
            else:
                ev.append({"type": "false_prediction", "frame_index": i, "context": f.kind,
                           "predicted": f.visible, "origin": f.origin})
        # grouped informational / diagnostic runs
        if f.kind in ("pause", "unknown"):
            if run_kind != f.kind:
                run_kind, run_start = f.kind, i
        if run_kind and (i + 1 == len(frames) or frames[i + 1].kind != run_kind):
            if run_kind == "pause":
                ev.append({"type": "pause", "after_sign_index": f.boundary, "frame_range": [run_start, i + 1]})
            else:
                ev.append({"type": "unknown_sign", "frame_range": [run_start, i + 1],
                           "note": "unsupported-sign diagnostic; rejected frames, no model output exists"})
            run_kind = None
    return ev


def assemble_example(*, sample_id: str, split: str, clean: Sequence[str], frames: List[Frame],
                     cfg: GenConfig, conf: ConfusionModel, labels: Sequence[str], rng: random.Random,
                     generation_seed: int, scenario_type: str, template_id: str, timing_profile: str,
                     example_origin: str, jitter: float, t0: float, fixture_name: Optional[str] = None,
                     description: Optional[str] = None) -> dict:
    for f in frames:
        if f.top3 is None and f.guess is not None:
            f.top3 = _top3(rng, cfg, conf, labels, f.guess, f.conf)
    stream, tokens, ts, confs, top3s = [], [], [], [], []
    for i, f in enumerate(frames):
        t = max(0.0, t0 + i / cfg.fps + ((rng.random() * 2 - 1) * jitter / cfg.fps if jitter else 0.0))
        rec: Dict[str, Any] = {"timestamp": r4(t), "prediction": f.visible if f.visible is not None else REJECT_TOKEN,
                               "confidence": r4(f.conf), "accepted": f.visible is not None}
        if f.visible is None and f.guess is not None:
            rec["diagnostic_guess"] = {"label": f.guess, "confidence": r4(f.conf)}
        stream.append(rec)
        tokens.append(rec["prediction"])
        ts.append(rec["timestamp"])
        confs.append(rec["confidence"])
        top3s.append(f.top3)
    first: Dict[int, int] = {}
    last: Dict[int, int] = {}
    for i, f in enumerate(frames):
        if f.kind == "hold":
            first.setdefault(f.sign_index, i)  # type: ignore[arg-type]
            last[f.sign_index] = i  # type: ignore[index]
    events = derive_noise_events(clean, frames)
    missed = {e["sign_index"] for e in events if e["type"] == "missed_sign"}
    sign_alignment = []
    for k, lab in enumerate(clean):
        idxs = [i for i, f in enumerate(frames) if f.kind == "hold" and f.sign_index == k]
        n_ok = sum(1 for i in idxs if frames[i].visible == lab)
        sign_alignment.append({"sign_index": k, "label": lab, "frame_start": first[k],
                               "frame_end": last[k] + 1, "n_hold_frames": len(idxs),
                               "n_accepted_correct": n_ok, "missed": k in missed})
    pairs = []
    for k in range(len(clean) - 1):
        if clean[k] == clean[k + 1]:
            a, b = sign_alignment[k]["frame_start"], sign_alignment[k + 1]["frame_end"]
            merged = all(tokens[i] == clean[k] for i in range(a, b))
            pairs.append({"sign_index": k, "label": clean[k], "visually_merged": merged})
    ex = {
        "sample_id": sample_id, "split": split, "clean_sequence": list(clean),
        "raw_frame_stream": stream, "raw_tokens": tokens, "timestamps_seconds": ts,
        "confidence_scores": confs, "top3_predictions": top3s, "noise_events": events,
        "generation_seed": generation_seed, "scenario_type": scenario_type,
        "dataset_seed": cfg.seed, "template_id": template_id, "clean_sequence_id": seq_id(clean),
        "timing_profile": timing_profile, "confidence_source": "synthetic",
        "example_origin": example_origin, "schema_version": SCHEMA_VERSION,
        "sign_alignment": sign_alignment,
        "oracle_frame_alignment": [[f.kind, -1 if f.sign_index is None else f.sign_index,
                                    -1 if f.boundary is None else f.boundary] for f in frames],
        "diagnostics": {"intentional_repetition_pairs": pairs,
                        "oracle_only": True},
    }
    if fixture_name:
        ex["fixture_name"] = fixture_name
    if description:
        ex["description"] = description
    return ex


# ----------------------------------------------------------------------------
# Frame-stream synthesis (clean -> noisy)
# ----------------------------------------------------------------------------
def build_frames(cfg: GenConfig, rng: random.Random, clean: Sequence[str], labels: Sequence[str],
                 conf: ConfusionModel, profile: str) -> List[Frame]:
    prof = PROFILES[profile]
    K = len(clean)
    n_tr = max(0, cfg.transition_frames + prof["tr_delta"])
    pause_p = min(1.0, cfg.pause_rate * prof["pause_mult"])

    def rejected(kind, sign_index, boundary, truth, guess):
        return Frame(kind, sign_index, boundary, truth, None, guess, _rejected_conf(rng, cfg))

    def rej_guess(base):
        if base is not None and rng.random() < 0.6:
            return base
        return _wrong_label(rng, cfg, conf, labels, base)[0]

    def wrong_acc(kind, sign_index, boundary, truth, base, avoid=()):
        lab, origin = _wrong_label(rng, cfg, conf, labels, base, avoid)
        return Frame(kind, sign_index, boundary, truth, lab, lab, _accepted_conf(rng, cfg, False), origin)

    parts: List[List[Frame]] = []
    lead: List[Frame] = []
    if rng.random() < cfg.leading_reject_rate:
        lead = [rejected("leading", None, None, None, rej_guess(None)) for _ in range(rint(rng, 1, 3))]
    parts.append(lead)

    for k, lab in enumerate(clean):
        n_hold = rint(rng, *prof["hold"])
        missed = rng.random() < cfg.miss_rate
        mode = "reject" if rng.random() < cfg.miss_reject_fraction else "mis"
        consistent_wrong = None
        hold: List[Frame] = []
        for _ in range(n_hold):
            if missed:
                if mode == "reject":
                    hold.append(rejected("hold", k, None, lab, rej_guess(lab)))
                else:
                    if consistent_wrong is None or rng.random() > 0.7:
                        consistent_wrong = _wrong_label(rng, cfg, conf, labels, lab)
                    hold.append(Frame("hold", k, None, lab, consistent_wrong[0], consistent_wrong[0],
                                      _accepted_conf(rng, cfg, False), consistent_wrong[1]))
            else:
                r = rng.random()
                if r < cfg.hold_error_rate:
                    hold.append(wrong_acc("hold", k, None, lab, lab))
                elif r < cfg.hold_error_rate + cfg.hold_reject_rate:
                    hold.append(rejected("hold", k, None, lab, rej_guess(lab)))
                else:
                    hold.append(Frame("hold", k, None, lab, lab, lab, _accepted_conf(rng, cfg, True)))
        if not missed and not any(f.visible == lab for f in hold):
            hold[len(hold) // 2] = Frame("hold", k, None, lab, lab, lab, _accepted_conf(rng, cfg, True))
        parts.append(hold)

        gap: List[Frame] = []
        if k < K - 1:
            nxt = clean[k + 1]
            n_out = (n_tr + 1) // 2
            n_in = n_tr - n_out
            def tframe(neighbor_idx, neighbor_lab):
                r = rng.random()
                if r < cfg.transition_error_rate:
                    return wrong_acc("transition", None, k, None, neighbor_lab, avoid=(lab, nxt))
                if r < cfg.transition_error_rate + cfg.transition_reject_rate:
                    return rejected("transition", None, k, None, rej_guess(neighbor_lab))
                return Frame("transition", neighbor_idx, k, None, neighbor_lab, neighbor_lab,
                             _accepted_conf(rng, cfg, False), "neighbor")
            for _ in range(n_out):
                gap.append(tframe(k, lab))
            if rng.random() < cfg.false_insert_rate:
                for _ in range(rint(rng, 1, 2)):
                    gap.append(wrong_acc("inserted", None, k, None, lab, avoid=(lab, nxt)))
            if rng.random() < pause_p:
                for _ in range(rint(rng, 3, 8)):
                    gap.append(rejected("pause", None, k, None, rej_guess(None)))
            for _ in range(n_in):
                gap.append(tframe(k + 1, nxt))
        else:
            if rng.random() < cfg.trailing_reject_rate:
                gap = [rejected("trailing", None, None, None, rej_guess(None)) for _ in range(rint(rng, 1, 4))]
        parts.append(gap)

    if rng.random() < cfg.unknown_rate:
        block = [Frame("unknown", None, None, None, None, None, _rejected_conf(rng, cfg))
                 for _ in range(rint(rng, 2, 5))]
        # place inside a randomly chosen gap part (even indices 0,2,..: parts alternate gap/sign)
        gap_parts = [i for i in range(len(parts)) if i % 2 == 0]
        parts[pick(rng, gap_parts)].extend(block)
    return [f for p in parts for f in p]


# ----------------------------------------------------------------------------
# Hand-authored regression fixtures
# ----------------------------------------------------------------------------
def _H(k, lab, c):
    return Frame("hold", k, None, lab, lab, lab, c)
def _HR(k, lab, c, guess):
    return Frame("hold", k, None, lab, None, guess, c)
def _HF(k, lab, pred, c, origin="confusion"):
    return Frame("hold", k, None, lab, pred, pred, c, origin)
def _TR(b, c, guess):
    return Frame("transition", None, b, None, None, guess, c)
def _TF(b, pred, c, origin="random"):
    return Frame("transition", None, b, None, pred, pred, c, origin)
def _TN(b, nk, lab, c):
    return Frame("transition", nk, b, None, lab, lab, c, "neighbor")
def _TRAIL(c, guess):
    return Frame("trailing", None, None, None, None, guess, c)


def fixture_specs() -> List[dict]:
    """Hand-authored fixtures. 'clean' is authoritative and fixed; streams are explicit."""
    S: List[dict] = []
    gm, tm, pl, jn = "good morning", "team", "please", "join"
    base_hold = lambda: [_H(0, gm, .81), _H(0, gm, .84), _H(0, gm, .79)]
    S.append({"name": "spec_good_morning_team_please_join",
              "desc": "Spec example: good morning x3, rejection, team x2, please x2, join x2",
              "clean": [gm, tm, pl, jn],
              "frames": base_hold() + [_TR(0, .31, tm), _H(1, tm, .77), _H(1, tm, .80),
                                       _H(2, pl, .78), _H(2, pl, .83), _H(3, jn, .86), _H(3, jn, .82)]})
    S.append({"name": "missed_sign_team",
              "desc": "Same intended sequence; 'team' has no accepted prediction (all rejected)",
              "clean": [gm, tm, pl, jn],
              "frames": base_hold() + [_TR(0, .28, tm), _HR(1, tm, .35, tm), _HR(1, tm, .33, tm),
                                       _H(2, pl, .78), _H(2, pl, .83), _H(3, jn, .86), _H(3, jn, .82)]})
    for lab, tag in (("please", "please"), ("again", "again"), ("i need help", "i_need_help"),
                     ("understand", "understand")):
        S.append({"name": f"repeat_{tag}_separated",
                  "desc": f"'{lab}' signed twice (intentional repetition), a rejection frame between the holds",
                  "clean": [lab, lab],
                  "frames": [_H(0, lab, .80), _H(0, lab, .83), _H(0, lab, .78), _TR(0, .30, lab),
                             _H(1, lab, .79), _H(1, lab, .85), _H(1, lab, .81)]})
        S.append({"name": f"repeat_{tag}_merged",
                  "desc": f"'{lab}' signed twice but the raw tokens are one unbroken run (looks like one held sign)",
                  "clean": [lab, lab],
                  "frames": [_H(0, lab, .80), _H(0, lab, .83), _H(0, lab, .78),
                             _H(1, lab, .79), _H(1, lab, .85), _H(1, lab, .81)]})
        S.append({"name": f"single_{tag}_long_hold",
                  "desc": f"'{lab}' signed ONCE and held; raw tokens match the merged double-sign fixture",
                  "clean": [lab],
                  "frames": [_H(0, lab, c) for c in (.80, .83, .78, .79, .85, .81)]})
    ih, sk, op, fl = "i need help", "sick", "open", "file"
    S.append({"name": "emergency_triple_request",
              "desc": "Repeated emergency request, three intentional repetitions",
              "clean": [ih, ih, ih],
              "frames": [_H(0, ih, .82), _H(0, ih, .84), _TR(0, .29, ih), _H(1, ih, .80), _H(1, ih, .86),
                         _TR(1, .27, ih), _H(2, ih, .83), _H(2, ih, .81), _TRAIL(.2, ih)]})
    S.append({"name": "emergency_non_consecutive",
              "desc": "i need help -> please -> i need help (non-consecutive repeat)",
              "clean": [ih, pl, ih],
              "frames": [_H(0, ih, .82), _H(0, ih, .84), _H(0, ih, .80), _TR(0, .31, pl),
                         _H(1, pl, .77), _H(1, pl, .79), _TR(1, .26, ih),
                         _H(2, ih, .85), _H(2, ih, .83), _H(2, ih, .84)]})
    S.append({"name": "emergency_then_sick", "desc": "i need help -> sick",
              "clean": [ih, sk],
              "frames": [_H(0, ih, .81), _H(0, ih, .84), _TR(0, .30, sk), _H(1, sk, .78), _H(1, sk, .80)]})
    S.append({"name": "transition_noise",
              "desc": "please -> open -> file with a transition false prediction, rejections, a neighbor-sign "
                      "transition prediction and trailing rejections",
              "clean": [pl, op, fl],
              "frames": [_H(0, pl, .80), _H(0, pl, .83), _TF(0, "sun", .58), _TR(0, .31, op),
                         _H(1, op, .79), _H(1, op, .82), _TR(1, .40, fl), _TN(1, 2, fl, .61),
                         _H(2, fl, .84), _H(2, fl, .86), _H(2, fl, .85), _TRAIL(.22, fl), _TRAIL(.18, pl)]})
    S.append({"name": "non_consecutive_please",
              "desc": "please -> open -> file -> please (non-consecutive repetition)",
              "clean": [pl, op, fl, pl],
              "frames": [_H(0, pl, .80), _H(0, pl, .83), _TR(0, .3, op), _H(1, op, .78), _H(1, op, .82),
                         _TR(1, .3, fl), _H(2, fl, .8), _H(2, fl, .81), _TR(2, .3, pl),
                         _H(3, pl, .84), _H(3, pl, .82)]})
    S.append({"name": "false_prediction_in_hold",
              "desc": "good morning -> team with one wrong accepted frame inside the first hold",
              "clean": [gm, tm],
              "frames": [_H(0, gm, .81), _HF(0, gm, "sick", .56), _H(0, gm, .80), _TR(0, .3, tm),
                         _H(1, tm, .78), _H(1, tm, .82)]})
    return S


# ----------------------------------------------------------------------------
# Clean templates
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Template:
    template_id: str
    category: str
    clean: Tuple[str, ...]
    origin: str  # hand_authored | generated


def _seq_no_adjacent(rng, labels, n):
    seq: List[str] = []
    for _ in range(n):
        for _try in range(50):
            c = pick(rng, labels)
            if not seq or c != seq[-1]:
                break
        seq.append(c)
    return seq


def _gen_consecutive(rng, labels):
    base = _seq_no_adjacent(rng, labels, rint(rng, 1, 6))
    runs = 2 if (len(base) >= 3 and rng.random() < 0.2) else 1
    chosen = shuffled(rng, range(len(base)))[:runs]
    out: List[str] = []
    for i, l in enumerate(base):
        out.extend([l] * ((3 if rng.random() < 0.15 else 2) if i in chosen else 1))
    return out


def _gen_nonconsecutive(rng, labels):
    for _ in range(30):
        n = rint(rng, 3, 10)
        seq = _seq_no_adjacent(rng, labels, n)
        i = rint(rng, 0, n - 3)
        j = rint(rng, i + 2, n - 1)
        v = seq[i]
        if seq[j - 1] != v and (j + 1 == n or seq[j + 1] != v):
            seq[j] = v
            return seq
    a, b = pick(rng, labels), pick(rng, labels)
    return [a, b, a] if a != b else [a, labels[(labels.index(a) + 1) % len(labels)], a]


def _gen_emergency(rng, labels, assist):
    m = weighted_pick(rng, [(a, 3.0 if a == "i need help" else 1.0) for a in assist])
    others = [a for a in assist if a != m] or [l for l in labels if l != m]
    a = pick(rng, others) if rng.random() < 0.6 else _seq_no_adjacent(rng, [l for l in labels if l != m], 1)[0]
    pat = pick(rng, [[m] * 2, [m] * 3, [m, a, m], [a, m, m], [m, m, a], [m, a, m, a], [m, a, m, m]])
    seq = list(pat)
    for side in ("pre", "suf"):
        if rng.random() < 0.5:
            extra = _seq_no_adjacent(rng, labels, rint(rng, 1, 2))
            if side == "pre":
                if extra[-1] == seq[0]:
                    extra = extra[:-1]
                seq = extra + seq
            else:
                if extra[0] == seq[-1]:
                    extra = extra[1:]
                seq = seq + extra
    return seq


def build_templates(cfg: GenConfig, labels: Sequence[str]) -> Tuple[List[Template], List[dict], dict]:
    labels = list(labels)
    label_set = set(labels)
    rng = derive_rng(cfg.seed, "templates")
    T = math.ceil(cfg.num_samples / cfg.variants_per_template)
    notes: Dict[str, Any] = {"skipped_hand_phrases": [], "shortfalls": {}}
    seen: set = set()
    templates: List[Template] = []

    def add(cat: str, seq: Sequence[str], origin: str) -> bool:
        key = tuple(seq)
        if not key or key in seen:
            return False
        if any(l not in label_set for l in key) or REJECT_TOKEN in key:
            return False
        seen.add(key)
        templates.append(Template(f"T{len(templates):05d}", cat, key, origin))
        return True

    specs = fixture_specs()
    for s in specs:
        missing = [l for l in s["clean"] if l not in label_set]
        if missing:
            raise ConfigError(f"fixture {s['name']!r} needs labels absent from the vocabulary: {missing} "
                              f"(no label normalisation is performed)")
        add("fixture", s["clean"], "hand_authored")
    n_fixed = len(templates)

    phrases = []
    for ph in HAND_PHRASES:
        if all(l in label_set for l in ph):
            phrases.append(ph)
        else:
            notes["skipped_hand_phrases"].append(list(ph))
    n_phr = min(len(phrases), max(1, round(0.15 * T)))
    for ph in shuffled(rng, phrases)[:n_phr]:
        add("hand_phrase", ph, "hand_authored")

    n_single = min(len(labels), max(2, round(0.02 * T)))
    for l in shuffled(rng, labels):
        if n_single <= 0:
            break
        if add("single", (l,), "generated"):
            n_single -= 1

    assist = [a for a in ASSISTANCE_LABELS if a in label_set]
    weights = dict(CATEGORY_WEIGHTS)
    if not assist:
        weights.pop("emergency_repeat")
    remaining = T - len(templates)
    tw = sum(weights.values())
    quota = {c: int(remaining * w / tw) for c, w in weights.items()}
    for c in sorted(weights, key=lambda c: -weights[c]):
        if sum(quota.values()) >= remaining:
            break
        quota[c] += 1
    gens = {
        "short": lambda: _seq_no_adjacent(rng, labels, rint(rng, 2, 4)),
        "medium": lambda: _seq_no_adjacent(rng, labels, rint(rng, 5, 8)),
        "long": lambda: _seq_no_adjacent(rng, labels, rint(rng, 9, 16)),
        "consecutive_repeat": lambda: _gen_consecutive(rng, labels),
        "nonconsecutive_repeat": lambda: _gen_nonconsecutive(rng, labels),
        "emergency_repeat": lambda: _gen_emergency(rng, labels, assist),
    }
    shortfall = 0
    for cat in weights:
        got, attempts = 0, 0
        while got < quota[cat] and attempts < quota[cat] * 60 + 200:
            attempts += 1
            if add(cat, gens[cat](), "generated"):
                got += 1
        if got < quota[cat]:
            notes["shortfalls"][cat] = quota[cat] - got
            shortfall += quota[cat] - got
    attempts = 0
    while len(templates) < T and attempts < 100000:  # top up with medium templates
        attempts += 1
        add("medium", gens["medium"](), "generated")
    if len(templates) < T:
        raise ConfigError("could not generate enough unique clean templates; lower num_samples or raise variants")
    return templates, specs, notes


def assign_splits(cfg: GenConfig, templates: Sequence[Template]) -> Dict[str, str]:
    """Stratified-by-category assignment of whole templates to splits (prevents leakage)."""
    ratios = cfg.split_ratios
    by_cat: Dict[str, List[Template]] = defaultdict(list)
    for t in templates:
        by_cat[t.category].append(t)
    out: Dict[str, str] = {}
    for cat in sorted(by_cat):
        items = shuffled(derive_rng(cfg.seed, "split", cat), by_cat[cat])
        n = len(items)
        n_val, n_test = round(n * ratios[1]), round(n * ratios[2])
        if n >= 3:
            n_val, n_test = max(1, n_val), max(1, n_test)
        n_train = n - n_val - n_test
        for i, t in enumerate(items):
            out[t.template_id] = "train" if i < n_train else ("validation" if i < n_train + n_val else "test")
    return out


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
REQUIRED_KEYS = ("sample_id", "split", "clean_sequence", "raw_frame_stream", "raw_tokens",
                 "timestamps_seconds", "confidence_scores", "top3_predictions", "noise_events",
                 "generation_seed", "scenario_type")


def validate_example(ex: dict, label_set: set) -> List[str]:
    errs: List[str] = []
    for k in REQUIRED_KEYS:
        if k not in ex:
            errs.append(f"missing key {k}")
    if errs:
        return errs
    if ex["split"] not in SPLIT_NAMES:
        errs.append(f"bad split {ex['split']!r}")
    clean = ex["clean_sequence"]
    if not clean:
        errs.append("empty clean_sequence")
    for l in clean:
        if l == REJECT_TOKEN:
            errs.append("rejection token in clean_sequence")
        elif l not in label_set:
            errs.append(f"clean label not in vocabulary: {l!r}")
    n = len(ex["raw_frame_stream"])
    if n == 0:
        errs.append("empty raw_frame_stream")
    for k in ("raw_tokens", "timestamps_seconds", "confidence_scores", "top3_predictions"):
        if len(ex[k]) != n:
            errs.append(f"{k} length {len(ex[k])} != {n}")
    if errs:
        return errs
    prev_t = -1.0
    for i, (fr, tok, t, c, t3) in enumerate(zip(ex["raw_frame_stream"], ex["raw_tokens"],
                                                ex["timestamps_seconds"], ex["confidence_scores"],
                                                ex["top3_predictions"])):
        if fr.get("prediction") != tok or fr.get("timestamp") != t or fr.get("confidence") != c:
            errs.append(f"frame {i}: parallel lists disagree with raw_frame_stream")
        if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 or t <= prev_t:
            errs.append(f"frame {i}: timestamps not strictly increasing / invalid")
        prev_t = t if isinstance(t, (int, float)) else prev_t
        if not isinstance(c, (int, float)) or not math.isfinite(c) or not 0.0 <= c <= 1.0:
            errs.append(f"frame {i}: confidence out of [0,1]")
        acc = fr.get("accepted")
        if acc:
            if tok not in label_set:
                errs.append(f"frame {i}: accepted token not in vocabulary: {tok!r}")
        else:
            if tok != REJECT_TOKEN:
                errs.append(f"frame {i}: rejected frame has visible token {tok!r}")
            g = fr.get("diagnostic_guess")
            if g is not None and g.get("label") not in label_set:
                errs.append(f"frame {i}: diagnostic_guess label invalid")
        if tok == REJECT_TOKEN and acc:
            errs.append(f"frame {i}: rejection token marked accepted")
        if t3 is not None:
            if not (isinstance(t3, list) and len(t3) == 3 and all(x[0] in label_set for x in t3)
                    and len({x[0] for x in t3}) == 3
                    and all(0 <= x[1] <= 1 for x in t3) and t3[0][1] >= t3[1][1] >= t3[2][1]
                    and sum(x[1] for x in t3) <= 1.0 + 1e-6):
                errs.append(f"frame {i}: invalid top3")
            else:
                head = tok if acc else (fr.get("diagnostic_guess") or {}).get("label")
                if head != t3[0][0]:
                    errs.append(f"frame {i}: top3[0] != visible/diagnostic label")
    for e in ex["noise_events"]:
        if e.get("type") not in EVENT_TYPES:
            errs.append(f"unknown event type {e.get('type')!r}")
    if not isinstance(ex["generation_seed"], int):
        errs.append("generation_seed must be int")
    sa = ex.get("sign_alignment")
    if sa is not None:
        if len(sa) != len(clean):
            errs.append("sign_alignment length != clean length")
        else:
            missed_ev = {e["sign_index"] for e in ex["noise_events"] if e["type"] == "missed_sign"}
            end_prev = 0
            for k, s in enumerate(sa):
                if s["label"] != clean[k] or not (end_prev <= s["frame_start"] < s["frame_end"] <= n):
                    errs.append(f"sign_alignment[{k}] inconsistent")
                    break
                end_prev = s["frame_end"]
                ok = any(ex["raw_tokens"][i] == clean[k] for i in range(s["frame_start"], s["frame_end"]))
                if s["missed"] == ok or s["missed"] != (k in missed_ev):
                    errs.append(f"sign_alignment[{k}] missed flag inconsistent")
    oa = ex.get("oracle_frame_alignment")
    if oa is not None and len(oa) != n:
        errs.append("oracle_frame_alignment length != frame count")
    return errs


# ----------------------------------------------------------------------------
# Audit
# ----------------------------------------------------------------------------
def _summary(vals: List[float]) -> dict:
    if not vals:
        return {}
    s = sorted(vals)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"min": s[0], "p5": q(0.05), "median": q(0.5), "mean": round(sum(s) / len(s), 3),
            "p95": q(0.95), "max": s[-1]}


class AuditAccumulator:
    def __init__(self, labels: Sequence[str]):
        self.labels = list(labels)
        self.n = 0
        self.split_counts: Counter = Counter()
        self.seq_ids: Dict[str, set] = defaultdict(set)
        self.template_ids: Dict[str, set] = defaultdict(set)
        self.clean_len: List[int] = []
        self.raw_len: List[int] = []
        self.clean_len_hist: Counter = Counter()
        self.raw_len_hist: Counter = Counter()
        self.event_examples: Counter = Counter()
        self.event_totals: Counter = Counter()
        self.scenarios: Counter = Counter()
        self.scenarios_by_split: Dict[str, Counter] = defaultdict(Counter)
        self.profiles: Counter = Counter()
        self.clean_counts: Counter = Counter()
        self.raw_accepted_counts: Counter = Counter()
        self.clean_example_counts: Counter = Counter()
        self.adj_rep_examples = 0
        self.nonconsec_rep_examples = 0
        self.rep_pair_labels: Counter = Counter()
        self.nonconsec_labels: Counter = Counter()
        self.rep_pairs = 0
        self.rep_pairs_merged = 0
        self.cons_dup_pred = 0
        self.noncons_dup_pred = 0
        self.reject_hist: Counter = Counter()
        self.rejected_frames = 0
        self.total_frames = 0
        self.signs_total = 0
        self.signs_missed = 0
        self.no_accepted = 0
        self.transition_any = 0
        self.invalid: List[Tuple[str, List[str]]] = []
        self.invalid_count = 0
        self.sample_ids: set = set()
        self.dup_sample_ids = 0

    def add(self, ex: dict, errors: List[str]):
        self.n += 1
        sp = ex["split"]
        self.split_counts[sp] += 1
        self.seq_ids[sp].add(ex["clean_sequence_id"])
        self.template_ids[sp].add(ex["template_id"])
        if ex["sample_id"] in self.sample_ids:
            self.dup_sample_ids += 1
        self.sample_ids.add(ex["sample_id"])
        if errors:
            self.invalid_count += 1
            if len(self.invalid) < 20:
                self.invalid.append((ex["sample_id"], errors[:5]))
        clean, toks = ex["clean_sequence"], ex["raw_tokens"]
        self.clean_len.append(len(clean)); self.clean_len_hist[len(clean)] += 1
        self.raw_len.append(len(toks)); self.raw_len_hist[len(toks)] += 1
        self.scenarios[ex["scenario_type"]] += 1
        self.scenarios_by_split[sp][ex["scenario_type"]] += 1
        self.profiles[ex.get("timing_profile", "?")] += 1
        self.clean_counts.update(clean)
        self.clean_example_counts.update(set(clean))
        types = set()
        for e in ex["noise_events"]:
            types.add(e["type"]); self.event_totals[e["type"]] += 1
        for t in types:
            self.event_examples[t] += 1
        if any(t.startswith("transition_") for t in types):
            self.transition_any += 1
        # intentional repetition (from clean target)
        adj = [(i, clean[i]) for i in range(len(clean) - 1) if clean[i] == clean[i + 1]]
        if adj:
            self.adj_rep_examples += 1
            for _, l in adj:
                self.rep_pair_labels[l] += 1
        nonc = set()
        for i in range(len(clean)):
            for j in range(i + 2, len(clean)):
                if clean[i] == clean[j] and any(clean[x] != clean[i] for x in range(i + 1, j)):
                    nonc.add(clean[i])
        if nonc:
            self.nonconsec_rep_examples += 1
            self.nonconsec_labels.update(nonc)
        for p in ex.get("diagnostics", {}).get("intentional_repetition_pairs", []):
            self.rep_pairs += 1
            self.rep_pairs_merged += bool(p["visually_merged"])
        # raw stream
        rej = sum(1 for t in toks if t == REJECT_TOKEN)
        self.rejected_frames += rej; self.total_frames += len(toks)
        self.reject_hist[min(rej, 20)] += 1
        acc = [t for t in toks if t != REJECT_TOKEN]
        self.raw_accepted_counts.update(acc)
        if not acc:
            self.no_accepted += 1
        runs: Counter = Counter()
        cons = False
        prev = None
        for t in toks:
            if t != REJECT_TOKEN:
                if t == prev:
                    cons = True
                else:
                    runs[t] += 1
            prev = t
        self.cons_dup_pred += cons
        self.noncons_dup_pred += any(v > 1 for v in runs.values())
        for s in ex.get("sign_alignment", []):
            self.signs_total += 1
            self.signs_missed += bool(s["missed"])

    def finalize(self, *, config: dict, vocab_info: dict, confusion_info: dict, label_order: Sequence[str]) -> dict:
        n = max(1, self.n)
        pct = lambda x: round(100.0 * x / n, 2)
        cc, rc = self.clean_counts, self.raw_accepted_counts
        per_class = {l: {"clean_count": cc.get(l, 0), "clean_examples": self.clean_example_counts.get(l, 0),
                         "raw_accepted_count": rc.get(l, 0)} for l in label_order}
        cvals = [cc.get(l, 0) for l in label_order]
        mean_c = sum(cvals) / len(cvals)
        anomalies: List[str] = []
        flagged_lo = [l for l in label_order if cc.get(l, 0) < 0.5 * mean_c]
        flagged_hi = [l for l in label_order if cc.get(l, 0) > 2.0 * mean_c]
        zero_c = [l for l in label_order if cc.get(l, 0) == 0]
        zero_r = [l for l in label_order if rc.get(l, 0) == 0]
        imbalance = {"clean_max_over_min": round(max(cvals) / max(1, min(cvals)), 2),
                     "mean_clean_count": round(mean_c, 1),
                     "under_represented_lt_0.5x_mean": flagged_lo,
                     "over_represented_gt_2x_mean": flagged_hi}
        if zero_c: anomalies.append(f"labels never present in clean targets: {zero_c}")
        if zero_r: anomalies.append(f"labels never accepted in raw streams: {zero_r}")
        if flagged_hi: anomalies.append(f"over-represented in clean targets (>2x mean): {flagged_hi}")
        if flagged_lo: anomalies.append(f"under-represented in clean targets (<0.5x mean): {flagged_lo}")
        if self.invalid_count: anomalies.append(f"{self.invalid_count} examples failed schema validation")
        if self.dup_sample_ids: anomalies.append(f"{self.dup_sample_ids} duplicate sample_ids")
        if self.no_accepted: anomalies.append(f"{self.no_accepted} examples have no accepted prediction at all")
        if self.rep_pairs and self.rep_pairs_merged / self.rep_pairs > 0.3:
            anomalies.append(f"{round(100*self.rep_pairs_merged/self.rep_pairs,1)}% of intentional-repetition pairs "
                             f"are visually merged in the raw tokens (expected: this is the hard case)")
        tleak = {}
        names = list(SPLIT_NAMES)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                tleak[f"{a}&{b}"] = {"shared_clean_sequences": len(self.seq_ids[a] & self.seq_ids[b]),
                                     "shared_templates": len(self.template_ids[a] & self.template_ids[b])}
        if any(v["shared_clean_sequences"] or v["shared_templates"] for v in tleak.values()):
            anomalies.append("LEAKAGE: clean sequences/templates shared across splits")
        all_seq = set().union(*self.seq_ids.values()) if self.seq_ids else set()
        return {
            "disclaimer": "Synthetic data. Confidences, confusions and transition errors are generated, not "
                          "measured; nothing here estimates real-world sign-recognition accuracy.",
            "total_examples": self.n,
            "split_counts": dict(self.split_counts),
            "unique_clean_sequences": {"total": len(all_seq), **{s: len(self.seq_ids[s]) for s in SPLIT_NAMES}},
            "leakage_check": tleak,
            "clean_length": {"summary": _summary(self.clean_len), "histogram": dict(sorted(self.clean_len_hist.items()))},
            "raw_stream_length": {"summary": _summary(self.raw_len), "histogram_note": "see raw_length_histogram",
                                  "raw_length_histogram": dict(sorted(self.raw_len_hist.items()))},
            "pct_examples_with_event_type": {t: pct(self.event_examples.get(t, 0)) for t in EVENT_TYPES},
            "total_events_by_type": {t: self.event_totals.get(t, 0) for t in EVENT_TYPES},
            "pct_examples_with_any_transition_event": pct(self.transition_any),
            "signs_missed": {"missed": self.signs_missed, "total_signs": self.signs_total,
                             "pct": round(100.0 * self.signs_missed / max(1, self.signs_total), 2)},
            "pct_examples_with_intentional_consecutive_repetition": pct(self.adj_rep_examples),
            "pct_examples_with_intentional_non_consecutive_repetition": pct(self.nonconsec_rep_examples),
            "repeated_sign_distribution": {
                "consecutive_pairs_by_label": dict(self.rep_pair_labels.most_common()),
                "non_consecutive_repeats_by_label": dict(self.nonconsec_labels.most_common())},
            "intentional_repetition_pairs": {"total": self.rep_pairs, "visually_merged_in_raw_tokens": self.rep_pairs_merged,
                                             "pct_merged": round(100.0 * self.rep_pairs_merged / max(1, self.rep_pairs), 2)},
            "pct_examples_with_consecutive_duplicate_predictions": pct(self.cons_dup_pred),
            "pct_examples_with_non_consecutive_duplicate_predictions": pct(self.noncons_dup_pred),
            "duplicate_prediction_definitions": {
                "consecutive": "two adjacent identical ACCEPTED tokens in raw_tokens",
                "non_consecutive": "an accepted label forming >=2 separate runs in raw_tokens (a rejection token "
                                   "between two identical labels counts as a separation)"},
            "rejection_tokens": {"total": self.rejected_frames, "frames": self.total_frames,
                                 "pct_of_frames": round(100.0 * self.rejected_frames / max(1, self.total_frames), 2),
                                 "per_example_histogram_capped_at_20": dict(sorted(self.reject_hist.items()))},
            "per_class": per_class,
            "class_imbalance": imbalance,
            "scenario_type_counts": dict(self.scenarios.most_common()),
            "scenario_type_counts_by_split": {s: dict(c.most_common()) for s, c in self.scenarios_by_split.items()},
            "timing_profile_counts": dict(self.profiles),
            "schema_validation": {"examples_checked": self.n, "examples_failed": self.invalid_count,
                                  "first_failures": self.invalid},
            "vocabulary_validation": vocab_info,
            "confusion_matrix": confusion_info,
            "generation_anomalies": anomalies,
            "config": config,
        }


def render_audit_md(a: dict) -> str:
    L: List[str] = []
    w = L.append
    w("# Isha Phase 2A — synthetic sequence dataset audit\n")
    w(f"> {a['disclaimer']}\n")
    v = a["vocabulary_validation"]
    w("## Provenance & validation\n")
    w(f"- Vocabulary: **{v.get('n_labels')}** labels from `{v.get('labels_path')}` "
      f"(order preserved from file; verified against ONNX: **{v.get('onnx_verification')}**)")
    if v.get("provisional"):
        w("- ⚠️ **PROVISIONAL VOCABULARY** — not taken from the real `models/labels.json`; regenerate before any use.")
    c = a["confusion_matrix"]
    w(f"- Confusion matrix: **{c['status']}** — {c['provenance']}")
    w(f"- Seed: `{a['config']['seed']}`; confusion seed: `{a['config']['confusion_seed']}`")
    s = a["schema_validation"]
    w(f"- Schema validation: {s['examples_checked'] - s['examples_failed']}/{s['examples_checked']} examples passed\n")
    w("## Size and splits\n")
    w(f"- Total examples: **{a['total_examples']}**; splits: {a['split_counts']}")
    w(f"- Unique clean sequences: {a['unique_clean_sequences']}")
    w(f"- Leakage check (shared across splits): {a['leakage_check']}\n")
    w("## Lengths\n")
    w(f"- Clean length: {a['clean_length']['summary']}")
    w(f"- Raw frame-stream length: {a['raw_stream_length']['summary']}\n")
    w("## Noise coverage (% of examples containing each event type)\n")
    w("| event type | % examples | total events |\n|---|---:|---:|")
    for t in EVENT_TYPES:
        w(f"| {t} | {a['pct_examples_with_event_type'][t]} | {a['total_events_by_type'][t]} |")
    w(f"\n- Any transition-related event: {a['pct_examples_with_any_transition_event']}%")
    m = a["signs_missed"]
    w(f"- Missed signs: {m['missed']}/{m['total_signs']} ({m['pct']}%)\n")
    w("## Repetition\n")
    w(f"- Intentional consecutive repetition in clean target: {a['pct_examples_with_intentional_consecutive_repetition']}%")
    w(f"- Intentional non-consecutive repetition in clean target: {a['pct_examples_with_intentional_non_consecutive_repetition']}%")
    ip = a["intentional_repetition_pairs"]
    w(f"- Intentional repeat pairs visually merged in raw tokens: {ip['visually_merged_in_raw_tokens']}/{ip['total']} ({ip['pct_merged']}%)")
    w(f"- Examples with consecutive duplicate predictions: {a['pct_examples_with_consecutive_duplicate_predictions']}%")
    w(f"- Examples with non-consecutive duplicate predictions: {a['pct_examples_with_non_consecutive_duplicate_predictions']}%")
    w(f"- Definitions: {a['duplicate_prediction_definitions']}\n")
    w("## Rejection tokens\n")
    r = a["rejection_tokens"]
    w(f"- {r['total']} of {r['frames']} frames ({r['pct_of_frames']}%); per-example histogram (capped at 20): {r['per_example_histogram_capped_at_20']}\n")
    w("## Scenario / timing distribution\n")
    w(f"- Scenario types: {a['scenario_type_counts']}")
    w(f"- Timing profiles: {a['timing_profile_counts']}\n")
    w("## Per-class frequency\n")
    w("| label | clean count | clean examples | raw accepted |\n|---|---:|---:|---:|")
    for l, d in a["per_class"].items():
        w(f"| {l} | {d['clean_count']} | {d['clean_examples']} | {d['raw_accepted_count']} |")
    w(f"\nImbalance: {a['class_imbalance']}\n")
    w("## Anomalies\n")
    if a["generation_anomalies"]:
        for x in a["generation_anomalies"]:
            w(f"- {x}")
    else:
        w("- none detected")
    w("\n## Configuration\n")
    w("```json\n" + json.dumps(a["config"], indent=2, sort_keys=True) + "\n```")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def write_atomic(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def resolve_output_dir(base: str, overwrite: bool) -> Tuple[Path, bool]:
    b = Path(base)
    if overwrite or not any((b / n).exists() for n in OUTPUT_FILENAMES):
        return b, False
    v = 2
    while True:
        cand = b / f"isha_seq_v{v}"
        if not any((cand / n).exists() for n in OUTPUT_FILENAMES):
            return cand, True
        v += 1


def verify_output_dir(out_dir: Path, labels: Sequence[str]) -> dict:
    """Reload everything from disk and re-validate (round-trip check)."""
    label_set = set(labels)
    res: Dict[str, Any] = {"files": {}, "failed_examples": 0, "duplicate_sample_ids": 0}
    seqs: Dict[str, set] = {}
    seen: set = set()
    for split, fn in SPLIT_FILES.items():
        cnt, ids = 0, set()
        for ex in load_jsonl(out_dir / fn):
            cnt += 1
            if ex["split"] != split:
                res["failed_examples"] += 1
            if validate_example(ex, label_set):
                res["failed_examples"] += 1
            if ex["sample_id"] in seen:
                res["duplicate_sample_ids"] += 1
            seen.add(ex["sample_id"])
            ids.add(ex["clean_sequence_id"])
        res["files"][fn] = cnt
        seqs[split] = ids
    res["leakage"] = {f"{a}&{b}": len(seqs[a] & seqs[b]) for a in SPLIT_NAMES for b in SPLIT_NAMES if a < b}
    fx = 0
    for ex in load_jsonl(out_dir / FIXTURES_FILE):
        fx += 1
        if validate_example(ex, label_set):
            res["failed_examples"] += 1
        for s, ids in seqs.items():  # a fixture's clean sequence may only live in its own split
            if s != ex["split"] and ex["clean_sequence_id"] in ids:
                res["leakage"][f"fixture:{ex['fixture_name']}&{s}"] = 1
    res["files"][FIXTURES_FILE] = fx
    res["ok"] = (res["failed_examples"] == 0 and res["duplicate_sample_ids"] == 0
                 and not any(res["leakage"].values()))
    return res


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def run_generation(cfg: GenConfig, log=print) -> dict:
    cfg.validate()
    labels = load_labels(cfg.labels_path, cfg.expected_num_labels)
    onnx_info = inspect_onnx(cfg.onnx_path, len(labels))
    if cfg.confusion_path:
        conf = load_confusion(cfg.confusion_path, labels)
    else:
        conf = make_synthetic_confusion(labels, cfg.confusion_seed, cfg.synthetic_confusion_diag)
    out_dir, versioned = resolve_output_dir(cfg.out_dir, cfg.overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    if versioned:
        log(f"[info] outputs already exist in {cfg.out_dir}; writing to new directory {out_dir}")

    templates, specs, tnotes = build_templates(cfg, labels)
    split_of = assign_splits(cfg, templates)
    base, rem = divmod(cfg.num_samples, len(templates))
    label_set = set(labels)
    acc = AuditAccumulator(labels)
    hashes: Dict[str, dict] = {}
    profile_items = [(p, w) for p, w in sorted(cfg.timing_weights.items())]
    tcount_by_split: Counter = Counter()

    order = {t.template_id: i for i, t in enumerate(templates)}
    for split in SPLIT_NAMES:
        fn = SPLIT_FILES[split]
        h = hashlib.sha256()
        count = 0
        tmp = (out_dir / fn).with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for t in templates:
                if split_of[t.template_id] != split:
                    continue
                tcount_by_split[split] += 1
                nv = base + (1 if order[t.template_id] < rem else 0)
                for v in range(nv):
                    gseed = derive_seed_int(cfg.seed, "example", t.template_id, v)
                    rng = random.Random(gseed)
                    prof = weighted_pick(rng, profile_items)
                    frames = build_frames(cfg, rng, t.clean, labels, conf, prof)
                    ex = assemble_example(
                        sample_id=f"{t.template_id}_v{v:03d}", split=split, clean=t.clean, frames=frames,
                        cfg=cfg, conf=conf, labels=labels, rng=rng, generation_seed=gseed,
                        scenario_type=t.category, template_id=t.template_id, timing_profile=prof,
                        example_origin="generated", jitter=cfg.timestamp_jitter,
                        t0=cfg.timestamp_jitter / cfg.fps + rng.random() * 0.3)
                    errs = validate_example(ex, label_set)
                    acc.add(ex, errs)
                    line = dumps(ex) + "\n"
                    fh.write(line)
                    h.update(line.encode("utf-8"))
                    count += 1
        os.replace(tmp, out_dir / fn)
        hashes[fn] = {"sha256": h.hexdigest(), "records": count, "bytes": (out_dir / fn).stat().st_size}
        log(f"[info] wrote {fn}: {count} examples")

    # fixtures (hand-authored streams, no RNG for timestamps/confidences)
    split_by_seq = {seq_id(t.clean): split_of[t.template_id] for t in templates}
    tid_by_seq = {seq_id(t.clean): t.template_id for t in templates}
    h = hashlib.sha256()
    lines = []
    for s in specs:
        sid = seq_id(s["clean"])
        frames = [Frame(**{**f.__dict__, "top3": None}) for f in s["frames"]]
        ex = assemble_example(
            sample_id=f"fixture_{s['name']}", split=split_by_seq[sid], clean=s["clean"], frames=frames,
            cfg=cfg, conf=conf, labels=labels, rng=derive_rng(0, "fixture-top3", s["name"]),
            generation_seed=0, scenario_type=f"fixture/{s['name']}", template_id=tid_by_seq[sid],
            timing_profile="hand_authored", example_origin="hand_authored_fixture", jitter=0.0, t0=0.0,
            fixture_name=s["name"], description=s["desc"])
        errs = validate_example(ex, label_set)
        if errs:
            raise ConfigError(f"fixture {s['name']} failed validation: {errs}")
        line = dumps(ex) + "\n"
        lines.append(line)
        h.update(line.encode("utf-8"))
    write_atomic(out_dir / FIXTURES_FILE, "".join(lines))
    hashes[FIXTURES_FILE] = {"sha256": h.hexdigest(), "records": len(lines),
                             "bytes": (out_dir / FIXTURES_FILE).stat().st_size}

    conf_doc = {"status": conf.status, "provenance": conf.provenance, "labels": conf.labels,
                "matrix": conf.matrix, "row_semantics": "row = intended/true class; column = predicted class",
                "seed": cfg.confusion_seed if conf.status == "synthetic_unvalidated" else None}
    write_atomic(out_dir / CONFUSION_FILE, json.dumps(conf_doc, sort_keys=True))
    hashes[CONFUSION_FILE] = {"sha256": hashlib.sha256((out_dir / CONFUSION_FILE).read_bytes()).hexdigest()}

    verification = verify_output_dir(out_dir, labels)
    vocab_info = {
        "labels_path": cfg.labels_path, "n_labels": len(labels), "provisional": cfg.vocab_provisional,
        "order_source": "labels file index order; never sorted, merged or renamed",
        "rejection_token": REJECT_TOKEN, "rejection_token_in_vocabulary": REJECT_TOKEN in labels,
        "onnx": onnx_info,
        "onnx_verification": ("class count confirmed" if onnx_info.get("output_dim_matches_labels")
                              else f"not performed ({onnx_info.get('status')})"),
    }
    conf_info = {"status": conf.status, "provenance": conf.provenance}
    audit = acc.finalize(config=cfg.to_json(), vocab_info=vocab_info, confusion_info=conf_info, label_order=labels)
    audit["post_write_verification"] = verification
    audit["template_generation_notes"] = tnotes
    audit["template_counts"] = {"total": len(templates), "by_split": dict(tcount_by_split),
                                "by_category": dict(Counter(t.category for t in templates))}
    if not verification["ok"]:
        audit["generation_anomalies"].append("post-write verification FAILED")
    write_atomic(out_dir / AUDIT_JSON_FILE, json.dumps(audit, indent=2, sort_keys=True))
    write_atomic(out_dir / AUDIT_MD_FILE, render_audit_md(audit))

    fingerprint = hashlib.sha256("|".join(
        hashes[f]["sha256"] for f in list(SPLIT_FILES.values()) + [FIXTURES_FILE, CONFUSION_FILE]).encode()).hexdigest()
    manifest = {
        "schema_version": SCHEMA_VERSION, "generator_version": GENERATOR_VERSION,
        "python_version": sys.version.split()[0], "dataset_seed": cfg.seed,
        "config": cfg.to_json(), "output_dir": str(out_dir), "output_dir_was_versioned": versioned,
        "vocabulary": {**vocab_info, "labels": labels},
        "confusion_matrix": conf_info,
        "counts": {"total_examples": acc.n, "split_examples": dict(acc.split_counts),
                   "templates": audit["template_counts"], "fixtures": len(specs)},
        "files": hashes, "logical_fingerprint_sha256": fingerprint,
        "reproducibility": "identical config+seed+Python major version reproduces identical file hashes",
        "disclaimers": ["synthetic data; not real-world accuracy evidence", "confidences are synthetic, not model probabilities",
                        "transition errors are synthetic sequence errors, not validated hand trajectories",
                        "Phase 1 ONNX model, preprocessing and threshold are untouched"],
        "post_write_verification_ok": verification["ok"],
    }
    write_atomic(out_dir / MANIFEST_FILE, json.dumps(manifest, indent=2, sort_keys=True))
    manifest["_audit"] = audit
    return manifest


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_timing_weights(s: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        for part in s.split(","):
            k, v = part.split("=")
            out[k.strip()] = float(v)
    except ValueError as e:
        raise ConfigError(f"--timing-weights must look like normal=0.5,rapid=0.5: {e}") from e
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = GenConfig()
    skip = {"split_ratios", "timing_weights", "allow_small", "overwrite", "vocab_provisional", "confusion_path"}
    for f in fields(GenConfig):
        if f.name in skip:
            continue
        v = getattr(d, f.name)
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, default=v,
                       type=(int if isinstance(v, int) and not isinstance(v, bool) else
                             float if isinstance(v, float) else str))
    p.add_argument("--confusion-path", default=None, help="empirical confusion JSON {labels, matrix}")
    p.add_argument("--split-ratios", type=float, nargs=3, default=list(d.split_ratios),
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--timing-weights", default=None, help="e.g. normal=0.55,slow_hold=0.15,rapid=0.15,pause_heavy=0.15")
    p.add_argument("--allow-small", action="store_true", help="allow num-samples below --min-samples (dev/test only)")
    p.add_argument("--overwrite", action="store_true", help="replace existing outputs instead of versioning")
    p.add_argument("--vocab-provisional", action="store_true",
                   help="mark the vocabulary as unverified/provisional in manifest and audit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        kw = {f.name: getattr(args, f.name) for f in fields(GenConfig) if hasattr(args, f.name)}
        kw["split_ratios"] = tuple(args.split_ratios)
        kw["timing_weights"] = (parse_timing_weights(args.timing_weights) if args.timing_weights
                                else dict(DEFAULT_TIMING_WEIGHTS))
        cfg = GenConfig(**kw)
        m = run_generation(cfg)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    a = m["_audit"]
    print(f"[done] {m['counts']['total_examples']} examples {m['counts']['split_examples']} -> {m['output_dir']}")
    print(f"[done] fingerprint {m['logical_fingerprint_sha256'][:16]}...  verification ok: {m['post_write_verification_ok']}")
    for x in a["generation_anomalies"]:
        print(f"[anomaly] {x}")
    return 0 if m["post_write_verification_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
