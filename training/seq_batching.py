"""Batching for the Phase 2 models in plain NumPy (torch-free, so padding / lengths / special tokens are unit-tested).

``collate`` turns a list of :class:`seq_data.Example` into padded arrays. Only the model-input fields and the training
targets are read: ``Example.meta`` (oracle information) and the preserved-but-unused ``top3_*`` arrays never enter a batch.

Padding contract
----------------
* Frame inputs are padded to the longest utterance with ``token_id = 44`` and ``continuous = 0``. The pad values carry no
  meaning: models are given ``lengths`` (GRU, via packing) or a boolean ``src_pad_mask`` (Transformer, True = padding).
* CTC targets are right-padded with 0; ``target_lengths`` tells the loss where each target ends. 0 is a real sign id, so
  these pad values must never be interpreted without the lengths.
* Transformer targets: ``tgt_in = [BOS] + y`` and ``tgt_out = y + [EOS]``, both right-padded with PAD (44). Cross-entropy
  uses ``ignore_index = PAD_ID``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.inference.seq_features import BOS_ID, EOS_ID, NUM_CONTINUOUS, PAD_ID, REJECT_ID  # noqa: E402
from seq_data import Example  # noqa: E402

MODEL_BATCH_KEYS = ("token_ids", "continuous", "lengths", "src_pad_mask", "targets", "target_lengths", "tgt_in", "tgt_out")


def collate(examples: Sequence[Example], with_targets: bool = True) -> dict[str, np.ndarray]:
    """Pad a list of examples. With ``with_targets=False`` (inference) no target-derived array is produced at all."""
    if not examples:
        raise ValueError("empty batch")
    B = len(examples)
    lengths = np.array([e.num_frames for e in examples], dtype=np.int64)
    T = int(lengths.max())
    ids = np.full((B, T), REJECT_ID, dtype=np.int64)
    cont = np.zeros((B, T, NUM_CONTINUOUS), dtype=np.float32)
    for i, e in enumerate(examples):
        ids[i, :e.num_frames] = e.token_ids
        cont[i, :e.num_frames] = e.continuous
    batch = {"token_ids": ids, "continuous": cont, "lengths": lengths,
             "src_pad_mask": np.arange(T)[None, :] >= lengths[:, None]}
    if with_targets:
        tl = np.array([len(e.target) for e in examples], dtype=np.int64)
        L = int(tl.max())
        tgt = np.zeros((B, L), dtype=np.int64)
        tin = np.full((B, L + 1), PAD_ID, dtype=np.int64)
        tout = np.full((B, L + 1), PAD_ID, dtype=np.int64)
        for i, e in enumerate(examples):
            n = len(e.target)
            tgt[i, :n] = e.target
            tin[i, 0] = BOS_ID
            tin[i, 1:n + 1] = e.target
            tout[i, :n] = e.target
            tout[i, n] = EOS_ID
        batch.update(targets=tgt, target_lengths=tl, tgt_in=tin, tgt_out=tout)
    return batch


def length_bucketed_batches(lengths: Sequence[int], indices: Sequence[int], batch_size: int, rng: np.random.Generator,
                            shuffle: bool = True, pool_factor: int = 50) -> list[list[int]]:
    """Group indices into batches of similar length (less padding, faster GRUs).

    The indices are shuffled, split into pools of ``batch_size * pool_factor``, each pool is sorted by length and cut into
    batches, and the batch order is shuffled again. Every index appears exactly once.
    """
    idx = np.asarray(list(indices), dtype=np.int64)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    lens = np.asarray(lengths)
    batches: list[list[int]] = []
    pool = batch_size * pool_factor
    for s in range(0, len(idx), pool):
        chunk = idx[s:s + pool]
        chunk = chunk[np.argsort(lens[chunk], kind="stable")]
        batches.extend(chunk[b:b + batch_size].tolist() for b in range(0, len(chunk), batch_size))
    if shuffle:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def curriculum_indices(lengths: Sequence[int], epoch: int, curriculum_epochs: int = 3, start_fraction: float = 0.4) -> np.ndarray:
    """Curriculum on a NON-oracle difficulty signal: the number of input frames (shorter = easier, fewer ghosts and holds).

    Epoch 0 uses the shortest ``start_fraction`` of the data, then the fraction grows linearly so that epoch
    ``curriculum_epochs`` (and every later epoch) uses all of it, including the long streams with heavy duplicate holds,
    pauses, transition ghosts and repetitions. Oracle noise labels are deliberately not used.
    """
    lens = np.asarray(lengths)
    n = len(lens)
    if curriculum_epochs <= 0 or epoch >= curriculum_epochs:
        return np.arange(n)
    frac = start_fraction + (1.0 - start_fraction) * epoch / curriculum_epochs
    k = max(1, int(round(frac * n)))
    return np.argsort(lens, kind="stable")[:k]
