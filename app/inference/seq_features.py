"""Phase 2 sequence-correction vocabulary and per-frame features (torch-free, shared by training and inference).

Input vocabulary (45): 0..43 = the Phase 1 classes in ``models/labels.json`` index order,
44 = ``{nothing is predicted}`` (input only).
Per-frame model input: ``token_id`` (embedded) + 7 continuous features, in this order::

    0 confidence                 in [0, 1]
    1 delta_t_prev               seconds to the previous frame, clipped to [0, 2]; 0 for the first frame
    2 delta_t_next               seconds to the next frame, clipped to [0, 2]; 0 for the last frame
    3 same_as_prev               1.0 if token == previous token (0.0 for the first frame)
    4 same_as_next               1.0 if token == next token (0.0 for the last frame)
    5 is_rejected                1.0 if token == 44
    6 local_run_length           length of the contiguous identical-token run containing the frame,
                                 divided by RUN_CAP and clipped to 1.0

Choices the spec left open (stated so training and inference cannot drift): boundary deltas/neighbour flags are
0; ``local_run_length`` is normalised by a fixed cap of 20 frames (not by sequence length, so a 3-frame hold
means the same thing in a short and a long utterance); runs of rejected frames count as runs too.

Output vocabularies: BiGRU-CTC 45 logits (0..43 signs, 44 = ``<ctc_blank>``); Transformer 47 tokens
(0..43 signs, 44 = ``<pad>``, 45 = ``<bos>``, 46 = ``<eos>``). Targets are strictly 0..43.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

NUM_SIGNS = 44
REJECT_TOKEN = "{nothing is predicted}"
REJECT_ID = 44
INPUT_VOCAB_SIZE = 45
CTC_BLANK_ID = 44
CTC_OUTPUT_SIZE = 45
PAD_ID, BOS_ID, EOS_ID = 44, 45, 46
TRANSFORMER_VOCAB_SIZE = 47
MAX_DELTA_T = 2.0
RUN_CAP = 20.0
NUM_CONTINUOUS = 7
FEATURE_NAMES = ("confidence", "delta_t_prev", "delta_t_next", "same_as_prev", "same_as_next",
                 "is_rejected", "local_run_length")


class Vocabulary:
    """Label <-> id mapping taken verbatim from a labels list; never sorted or re-derived."""

    def __init__(self, labels: Sequence[str]):
        labels = list(labels)
        if len(labels) != NUM_SIGNS:
            raise ValueError(f"expected {NUM_SIGNS} labels, got {len(labels)}")
        if len(set(labels)) != len(labels):
            raise ValueError("labels contain duplicates")
        if REJECT_TOKEN in labels:
            raise ValueError("the rejection token must not be a sign label")
        self.labels = labels
        self.label_to_id = {l: i for i, l in enumerate(labels)}

    def encode_tokens(self, tokens: Iterable) -> list[int]:
        """Frame tokens -> input ids. ``None`` and the rejection string both become 44; unknown labels raise."""
        out = []
        for t in tokens:
            if t is None or t == REJECT_TOKEN:
                out.append(REJECT_ID)
            elif t in self.label_to_id:
                out.append(self.label_to_id[t])
            else:
                raise ValueError(f"unknown token {t!r}")
        return out

    def encode_clean(self, sequence: Iterable[str]) -> list[int]:
        """Target sequence -> ids 0..43. The rejection token is never a valid target."""
        out = []
        for t in sequence:
            if t not in self.label_to_id:
                raise ValueError(f"invalid target label {t!r}")
            out.append(self.label_to_id[t])
        return out

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.labels[int(i)] for i in ids]


def load_vocabulary(labels_json: str | Path) -> Vocabulary:
    return Vocabulary(json.loads(Path(labels_json).read_text(encoding="utf-8"))["labels"])


def frame_features(token_ids: Sequence[int], confidences: Sequence[float],
                   timestamps: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(token_ids int64 [T], continuous float32 [T, 7])`` for one utterance."""
    ids = np.asarray(token_ids, dtype=np.int64)
    conf = np.asarray(confidences, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    T = len(ids)
    if T == 0:
        raise ValueError("empty frame sequence")
    if not (len(conf) == len(ts) == T):
        raise ValueError("token_ids, confidences and timestamps must have the same length")
    if ids.min() < 0 or ids.max() >= INPUT_VOCAB_SIZE:
        raise ValueError("token id outside 0..44")
    if not (np.all(np.isfinite(conf)) and conf.min() >= 0.0 and conf.max() <= 1.0):
        raise ValueError("confidences must be finite and within [0, 1]")
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) < 0):
        raise ValueError("timestamps must be finite and non-decreasing")

    dt = np.diff(ts)
    prev = np.zeros(T); nxt = np.zeros(T)
    prev[1:] = np.clip(dt, 0.0, MAX_DELTA_T)
    nxt[:-1] = np.clip(dt, 0.0, MAX_DELTA_T)
    same_prev = np.zeros(T); same_next = np.zeros(T)
    same_prev[1:] = ids[1:] == ids[:-1]
    same_next[:-1] = ids[:-1] == ids[1:]
    run = np.zeros(T)
    start = 0
    for i in range(1, T + 1):
        if i == T or ids[i] != ids[start]:
            run[start:i] = i - start
            start = i
    cont = np.stack([conf, prev, nxt, same_prev, same_next, (ids == REJECT_ID).astype(np.float64),
                     np.minimum(run / RUN_CAP, 1.0)], axis=1).astype(np.float32)
    return ids, cont


def example_to_arrays(example: dict, vocab: Vocabulary) -> dict:
    """Convert one dataset record to model arrays. Only the non-oracle input fields are read."""
    ids, cont = frame_features(vocab.encode_tokens(example["raw_tokens"]),
                               example["confidence_scores"], example["timestamps_seconds"])
    return {"token_ids": ids, "continuous": cont,
            "target": np.asarray(vocab.encode_clean(example["clean_sequence"]), dtype=np.int64)}


def vocabulary_contract(vocab: Vocabulary) -> dict:
    """Content of ``models/isha_seq_vocab.json``: the exact vocabulary/feature contract the Phase 2 models use."""
    import hashlib
    return {
        "schema_version": 2,
        "labels": vocab.labels,
        "label_to_id": dict(vocab.label_to_id),                  # explicit mapping, identical to ``labels`` index order
        "labels_sha256": hashlib.sha256(json.dumps(vocab.labels, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "labels_source": "models/labels.json (canonical Phase 1 order; never sorted or re-derived)",
        "input_vocabulary": {"size": INPUT_VOCAB_SIZE, "signs": "0..43 (labels order)", "reject_id": REJECT_ID,
                             "reject_token": REJECT_TOKEN},
        "ctc_output": {"size": CTC_OUTPUT_SIZE, "blank_id": CTC_BLANK_ID},
        "transformer_output": {"size": TRANSFORMER_VOCAB_SIZE, "pad_id": PAD_ID, "bos_id": BOS_ID, "eos_id": EOS_ID},
        "features": {"continuous": list(FEATURE_NAMES), "max_delta_t_seconds": MAX_DELTA_T, "run_length_cap": RUN_CAP},
    }
