#!/usr/bin/env python3
"""Decoding, candidate scoring features and reranker plumbing for the Phase 2 ensemble (NumPy only, torch-free).

Everything here runs on plain arrays, so the same code serves training-time evaluation (PyTorch outputs), ONNX
Runtime inference, and the unit tests (which check the CTC routines against brute-force path enumeration).

Contracts (see ``app/inference/seq_features.py``)::

    CTC output   : 45 classes, 0..43 signs, 44 = <ctc_blank>
    Transformer  : 47 tokens , 0..43 signs, 44 = <pad>, 45 = <bos>, 46 = <eos>
    Targets      : strictly 0..43; the input-only ``{nothing is predicted}`` id (44) is never a target.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.inference.seq_features import (BOS_ID, CTC_BLANK_ID, EOS_ID, NUM_SIGNS, PAD_ID, REJECT_ID,  # noqa: E402,F401
                                         TRANSFORMER_VOCAB_SIZE)
from app.inference.seq_lm import BigramLM  # noqa: E402

NEG_INF = -np.inf


# ------------------------------------------------------------------------------------------------ numerics
def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    return x - m - np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))


# ------------------------------------------------------------------------------------------------ CTC
def ctc_collapse(path: Sequence[int], blank: int = CTC_BLANK_ID) -> list[int]:
    """CTC many-to-one map: merge repeats, THEN drop blanks. ``[a, a, blank, a]`` -> ``[a, a]``; ``[a, a]`` -> ``[a]``."""
    out, prev = [], None
    for p in path:
        p = int(p)
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out


def ctc_greedy(logp: np.ndarray, blank: int = CTC_BLANK_ID) -> list[int]:
    """Best-path decoding of ``logp [T, C]``."""
    return ctc_collapse(np.argmax(logp, axis=-1), blank)


def ctc_sequence_logprob(logp: np.ndarray, target: Sequence[int], blank: int = CTC_BLANK_ID) -> float:
    """Exact ``log P(target | x)``: the CTC forward algorithm over ``logp [T, C]`` (rows are log-probabilities).

    Returns ``-inf`` when the target cannot be aligned (e.g. fewer frames than needed, counting the mandatory blank
    between two identical neighbours). Equals ``-CTCLoss(reduction='sum')`` for the same input.
    """
    logp = np.asarray(logp, dtype=np.float64)
    T = logp.shape[0]
    target = [int(t) for t in target]
    L = len(target)
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = target
    S = len(ext)
    alpha = np.full(S, NEG_INF)
    alpha[0] = logp[0, ext[0]]
    if S > 1:
        alpha[1] = logp[0, ext[1]]
    # the skip transition s-2 -> s is allowed only onto a non-blank that differs from ext[s-2]
    skip_ok = np.zeros(S, dtype=bool)
    if S > 2:
        skip_ok[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    with np.errstate(all="ignore"):
        for t in range(1, T):
            a1 = np.concatenate(([NEG_INF], alpha[:-1]))
            a2 = np.concatenate(([NEG_INF, NEG_INF], alpha[:-2])) if S > 1 else np.full(S, NEG_INF)
            a2 = np.where(skip_ok, a2, NEG_INF)
            alpha = np.logaddexp(np.logaddexp(alpha, a1), a2) + logp[t, ext]
        total = np.logaddexp(alpha[-1], alpha[-2]) if S > 1 else alpha[-1]
    return float(total)


def ctc_prefix_beam_search(logp: np.ndarray, beam_width: int = 5, blank: int = CTC_BLANK_ID, top_n: int | None = None,
                           prune_logp: float = -9.2) -> list[tuple[tuple, float]]:
    """CTC prefix beam search over ``logp [T, C]``.

    Returns up to ``top_n`` (default ``beam_width``) ``(sequence, log_prob)`` pairs, best first. Probabilities of different
    alignments that collapse to the same sequence are SUMMED (that is what separates this from best-path decoding), and a
    repeated label needs an intervening blank, so ``please please`` is representable and is not merged into ``please``.

    ``prune_logp``: per frame, only symbols with ``log p > prune_logp`` (about 1e-4) are expanded. This makes the search
    approximate for pathological inputs; use :func:`ctc_sequence_logprob` for the exact score of any returned sequence.
    ``prune_logp=-inf`` disables pruning (used by the tests to compare with brute force).
    """
    logp = np.asarray(logp, dtype=np.float64)
    T, C = logp.shape
    top_n = top_n or beam_width
    # beam: prefix -> (log p ending in blank, log p ending in non-blank)
    beam: dict[tuple, tuple[float, float]] = {(): (0.0, NEG_INF)}
    lae = np.logaddexp
    for t in range(T):
        row = logp[t]
        syms = [c for c in range(C) if row[c] > prune_logp or c == blank]
        nxt: dict[tuple, list[float]] = {}

        def add(prefix, pb, pnb):
            cur = nxt.get(prefix)
            if cur is None:
                nxt[prefix] = [pb, pnb]
            else:
                cur[0] = lae(cur[0], pb)
                cur[1] = lae(cur[1], pnb)

        for prefix, (pb, pnb) in beam.items():
            tot = lae(pb, pnb)
            for c in syms:
                p = row[c]
                if c == blank:
                    add(prefix, tot + p, NEG_INF)
                    continue
                last = prefix[-1] if prefix else None
                ext = prefix + (c,)
                if c == last:
                    add(ext, NEG_INF, pb + p)          # new copy of the label only after a blank
                    add(prefix, NEG_INF, pnb + p)      # ... otherwise the repeat stays inside the same label
                else:
                    add(ext, NEG_INF, tot + p)
        ranked = sorted(nxt.items(), key=lambda kv: -lae(kv[1][0], kv[1][1]))[:beam_width]
        beam = {k: (v[0], v[1]) for k, v in ranked}
    final = sorted(((k, float(lae(v[0], v[1]))) for k, v in beam.items()), key=lambda kv: -kv[1])
    return final[:top_n]


# ------------------------------------------------------------------------------------------------ Transformer glue
def pad_targets(candidates: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Teacher-forcing arrays for scoring: ``tgt_in = [BOS] + y`` and ``tgt_out = y + [EOS]``, right-padded with PAD.

    Because the decoder is causal, right padding cannot change any earlier position, so a padded batch scores each
    candidate exactly as it would be scored alone.
    """
    L = max(len(c) for c in candidates) + 1
    tin = np.full((len(candidates), L), PAD_ID, dtype=np.int64)
    tout = np.full((len(candidates), L), PAD_ID, dtype=np.int64)
    for i, c in enumerate(candidates):
        tin[i, 0] = BOS_ID
        tin[i, 1:len(c) + 1] = c
        tout[i, :len(c)] = c
        tout[i, len(c)] = EOS_ID
    return tin, tout


def sequence_logprobs_from_logprobs(log_probs: np.ndarray, tgt_out: np.ndarray) -> np.ndarray:
    """``log_probs [B, L, 47]`` (already log-softmaxed ONCE) and ``tgt_out [B, L]`` -> ``log P(y | x)`` per row."""
    lp = np.asarray(log_probs, dtype=np.float64)
    picked = np.take_along_axis(lp, tgt_out[..., None], axis=-1)[..., 0]
    return np.where(tgt_out == PAD_ID, 0.0, picked).sum(axis=1)


def greedy_step_choice(step_log_probs: np.ndarray) -> int:
    """Next token from one position's ``log_probs [47]``: argmax over signs and <eos>; <pad>/<bos> are never emitted."""
    v = np.asarray(step_log_probs, dtype=np.float64).copy()
    v[PAD_ID] = NEG_INF
    v[BOS_ID] = NEG_INF
    return int(np.argmax(v))


def transformer_greedy_decode(step_fn: Callable[[list[int]], np.ndarray], max_len: int) -> list[int]:
    """Greedy decoding. ``step_fn(tgt_in) -> log_probs [len(tgt_in), 47]``; only the last row is used. The ground truth is
    never an argument: the decoder sees only the tokens it has produced itself."""
    y: list[int] = []
    for _ in range(max_len):
        tok = greedy_step_choice(step_fn([BOS_ID] + y)[-1])
        if tok == EOS_ID:
            break
        y.append(tok)
    return y


# ------------------------------------------------------------------------------------------------ candidate features
CANDIDATE_FEATURES = ("bigru_ctc_logprob", "transformer_seq_logprob", "joint_neural_score", "bigram_lm_logprob",
                      "candidate_length", "length_ratio", "mean_matched_confidence", "mean_matched_run_length",
                      "consecutive_repeat_count", "nonconsecutive_repeat_count", "rejected_token_ratio",
                      # extras derived only from the candidate set / input (no ground truth):
                      "matched_token_fraction", "ctc_gap_to_best", "transformer_gap_to_best", "joint_gap_to_best")
JOINT_WEIGHTS = (0.55, 0.45)          # joint_neural_score = 0.55 * CTC + 0.45 * Transformer


def input_runs(token_ids: np.ndarray, confidences: np.ndarray) -> list[tuple[int, int, float]]:
    """Maximal runs of identical NON-rejected input tokens as ``(token, n_frames, mean_confidence)``."""
    runs, i, n = [], 0, len(token_ids)
    while i < n:
        j = i
        while j < n and token_ids[j] == token_ids[i]:
            j += 1
        if int(token_ids[i]) != REJECT_ID:
            runs.append((int(token_ids[i]), j - i, float(np.mean(confidences[i:j]))))
        i = j
    return runs


def match_candidate_to_runs(candidate: Sequence[int], runs: list[tuple[int, int, float]]) -> list[tuple[int, int, float] | None]:
    """Greedy left-to-right subsequence alignment of candidate tokens to input runs (no ground truth involved).

    Each candidate token takes the earliest not-yet-used run, after the previously matched run, with the same token;
    ``None`` when the input has no such run. So a candidate ``please please`` against ONE ``please`` run leaves the
    second ``please`` unmatched, which is exactly the evidence a reranker needs about a repetition.
    """
    out, r = [], 0
    for c in candidate:
        k = r
        while k < len(runs) and runs[k][0] != c:
            k += 1
        if k < len(runs):
            out.append(runs[k])
            r = k + 1
        else:
            out.append(None)
    return out


def repeat_counts(candidate: Sequence[int]) -> tuple[int, int]:
    """``(consecutive, non_consecutive)`` repeats: adjacent equal pairs, and re-occurrences of a label that are NOT adjacent."""
    consec = sum(1 for a, b in zip(candidate, candidate[1:]) if a == b)
    nonconsec = sum(1 for j, c in enumerate(candidate) if c in candidate[:j] and (j == 0 or candidate[j - 1] != c))
    return consec, nonconsec


@dataclass
class Candidate:
    tokens: tuple
    ctc_logprob: float = NEG_INF
    transformer_logprob: float = NEG_INF
    sources: tuple = ()               # which generators proposed it: ctc_beam_k / transformer_greedy


def candidate_feature_matrix(cands: list[Candidate], token_ids: np.ndarray, confidences: np.ndarray, lm: BigramLM) -> np.ndarray:
    """Feature rows (``[len(cands), len(CANDIDATE_FEATURES)]``) for ONE utterance's candidates.

    Inputs are the utterance's own input stream and the candidates; the reference sequence is never an argument.
    """
    runs = input_runs(token_ids, confidences)
    n_acc = int(np.sum(token_ids != REJECT_ID))
    rej_ratio = float(np.mean(token_ids == REJECT_ID))
    ctc = np.array([c.ctc_logprob for c in cands], dtype=np.float64)
    tf = np.array([c.transformer_logprob for c in cands], dtype=np.float64)
    # an unalignable candidate has ctc = -inf; keep features finite for the tree model
    finite = lambda a: np.where(np.isfinite(a), a, -1e4)                                   # noqa: E731
    ctc, tf = finite(ctc), finite(tf)
    joint = JOINT_WEIGHTS[0] * ctc + JOINT_WEIGHTS[1] * tf
    rows = []
    for i, c in enumerate(cands):
        toks = list(c.tokens)
        matches = match_candidate_to_runs(toks, runs)
        hit = [m for m in matches if m is not None]
        consec, nonconsec = repeat_counts(toks)
        rows.append([ctc[i], tf[i], joint[i], lm.logprob(toks), len(toks), len(toks) / max(1, n_acc),
                     float(np.mean([m[2] for m in hit])) if hit else 0.0,
                     float(np.mean([m[1] for m in hit])) if hit else 0.0,
                     consec, nonconsec, rej_ratio, len(hit) / max(1, len(toks)),
                     ctc[i] - ctc.max(), tf[i] - tf.max(), joint[i] - joint.max()])
    return np.asarray(rows, dtype=np.float64)


def merge_candidates(*groups: list[Candidate]) -> list[Candidate]:
    """Union by token tuple, keeping every score that any generator computed and remembering who proposed it."""
    merged: dict[tuple, Candidate] = {}
    for g in groups:
        for c in g:
            m = merged.get(c.tokens)
            if m is None:
                merged[c.tokens] = Candidate(c.tokens, c.ctc_logprob, c.transformer_logprob, tuple(c.sources))
            else:
                if m.ctc_logprob == NEG_INF:
                    m.ctc_logprob = c.ctc_logprob
                if m.transformer_logprob == NEG_INF:
                    m.transformer_logprob = c.transformer_logprob
                m.sources = tuple(dict.fromkeys(m.sources + tuple(c.sources)))
    return list(merged.values())


def pick_by_joint_score(cands: list[Candidate]) -> Candidate:
    """System 3: best ``0.55 * CTC + 0.45 * Transformer`` among the candidates (ties: earlier candidate)."""
    def key(c):
        a = c.ctc_logprob if np.isfinite(c.ctc_logprob) else -1e4
        b = c.transformer_logprob if np.isfinite(c.transformer_logprob) else -1e4
        return JOINT_WEIGHTS[0] * a + JOINT_WEIGHTS[1] * b
    return max(cands, key=key)


# ------------------------------------------------------------------------------------------------ reranker
RERANKER_PARAMS = dict(max_depth=4, n_estimators=120, learning_rate=0.08, random_state=42)


def validity_report(labels_by_utt: list[np.ndarray]) -> dict:
    """Is there enough supervision to train a reranker? ``labels_by_utt[i]`` is the 0/1 label vector of utterance i."""
    n_utt = len(labels_by_utt)
    cand = sum(len(x) for x in labels_by_utt)
    pos = int(sum(int(np.sum(x)) for x in labels_by_utt))
    with_pos = sum(1 for x in labels_by_utt if np.sum(x) > 0)
    ambiguous = sum(1 for x in labels_by_utt if 0 < np.sum(x) < len(x))        # has both a positive and a negative
    return {"utterances": n_utt, "candidates": cand, "positives": pos, "negatives": cand - pos,
            "positive_fraction": round(pos / max(1, cand), 4),
            "utterances_with_a_correct_candidate": with_pos,
            "oracle_candidate_recall_pct": round(100 * with_pos / max(1, n_utt), 2),     # reporting only (uses truth)
            "utterances_with_both_positive_and_negative_candidates": ambiguous,
            "utterances_with_a_single_candidate": sum(1 for x in labels_by_utt if len(x) == 1),
            "mean_candidates_per_utterance": round(cand / max(1, n_utt), 2),
            "enough_to_train": bool(ambiguous >= 200 and pos >= 200)}


class RerankerBackend:
    """XGBoost when installed, otherwise the documented scikit-learn gradient-boosting fallback."""

    def __init__(self, backend: str, model=None):
        self.backend, self.model = backend, model

    @staticmethod
    def available_backend(prefer: str = "auto") -> str:
        if prefer in ("auto", "xgboost"):
            try:
                import xgboost  # noqa: F401
                return "xgboost"
            except Exception:
                if prefer == "xgboost":
                    raise
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401  (scikit-learn fallback)
        return "sklearn_hist_gradient_boosting"

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, prefer: str = "auto") -> "RerankerBackend":
        backend = cls.available_backend(prefer)
        if backend == "xgboost":
            import xgboost as xgb
            clf = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **RERANKER_PARAMS)
            clf.fit(X, y)
            return cls(backend, clf)
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_depth=RERANKER_PARAMS["max_depth"], max_iter=RERANKER_PARAMS["n_estimators"],
                                             learning_rate=RERANKER_PARAMS["learning_rate"],
                                             random_state=RERANKER_PARAMS["random_state"])
        clf.fit(X, y)
        return cls(backend, clf)

    def score(self, X: np.ndarray) -> np.ndarray:
        """P(candidate is the exact clean sequence)."""
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)

    def save(self, directory: str | Path) -> str:
        """xgboost -> ``isha_seq_reranker.json`` (booster JSON). sklearn fallback -> ``isha_seq_reranker.sklearn.joblib``."""
        directory = Path(directory)
        if self.backend == "xgboost":
            path = directory / "isha_seq_reranker.json"
            self.model.get_booster().save_model(str(path))
        else:
            import joblib
            path = directory / "isha_seq_reranker.sklearn.joblib"
            joblib.dump(self.model, path)
        return str(path)

    @classmethod
    def load(cls, path: str | Path) -> "RerankerBackend":
        path = Path(path)
        if path.suffix == ".json":
            import xgboost as xgb
            clf = xgb.XGBClassifier()
            clf.load_model(str(path))
            return cls("xgboost", clf)
        import joblib
        return cls("sklearn_hist_gradient_boosting", joblib.load(path))


def pick_by_reranker(cands: list[Candidate], X: np.ndarray, reranker: RerankerBackend) -> Candidate:
    """System 4: the candidate with the highest reranker probability. Ties go to the higher joint neural score."""
    p = reranker.score(X)
    joint = X[:, CANDIDATE_FEATURES.index("joint_neural_score")]
    order = np.lexsort((-joint, -p))          # primary: probability (desc); secondary: joint score (desc)
    return cands[int(order[0])]


def save_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
