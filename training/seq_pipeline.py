"""End-to-end Phase 2 decoding behind a small backend interface (torch-free at import time).

One code path generates and scores candidates for BOTH the PyTorch models (training-time evaluation) and the exported
ONNX models (production-style inference), so the two cannot drift apart:

    backend.ctc_logprobs(token_ids, continuous)      -> [T, 45]   log-probabilities (softmax applied ONCE)
    backend.tf_logprobs(token_ids, continuous, tgt_in) -> [B, L, 47] log-probabilities (softmax applied ONCE)
    backend.tf_greedy(token_ids, continuous, max_len)  -> list[int]

``generate`` never receives the reference sequence. Ground truth appears only in :func:`label_candidates`, which assigns the
0/1 training labels of the reranker AFTER candidates and features exist.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.inference.seq_features import BOS_ID, CTC_BLANK_ID  # noqa: E402
from app.inference.seq_lm import BigramLM  # noqa: E402
from seq_decode import (Candidate, RerankerBackend, candidate_feature_matrix, ctc_greedy, ctc_prefix_beam_search,  # noqa: E402
                        ctc_sequence_logprob, log_softmax, merge_candidates, pad_targets, pick_by_joint_score,
                        pick_by_reranker, sequence_logprobs_from_logprobs, transformer_greedy_decode)


class Backend:
    """Duck-typed model interface. Subclasses implement ``ctc_logprobs`` and ``tf_logprobs``."""

    def ctc_logprobs(self, token_ids: np.ndarray, continuous: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def tf_logprobs(self, token_ids: np.ndarray, continuous: np.ndarray, tgt_in: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def tf_greedy(self, token_ids: np.ndarray, continuous: np.ndarray, max_len: int) -> list[int]:
        """Default: recompute the full decoder each step (no cache), which is all a monolithic ONNX graph can do."""
        def step(tgt_in: list[int]) -> np.ndarray:
            return self.tf_logprobs(token_ids, continuous, np.asarray([tgt_in], dtype=np.int64))[0]
        return transformer_greedy_decode(step, max_len)


@dataclass
class UtteranceResult:
    sample_id: str
    template_id: str
    candidates: list                    # list[Candidate], de-duplicated
    features: np.ndarray                # [n_candidates, len(CANDIDATE_FEATURES)]
    ctc_top1: tuple                     # System 2: best CTC prefix-beam sequence
    ctc_greedy: tuple                   # best-path decoding (reported as an extra line)
    transformer_greedy: tuple
    labels: np.ndarray | None = None    # 0/1 per candidate; filled by label_candidates, TRAINING/REPORTING ONLY
    meta: dict = field(default_factory=dict)


def generate(backend: Backend, sample_id: str, template_id: str, token_ids: np.ndarray, continuous: np.ndarray, lm: BigramLM,
             beam_width: int = 5, max_decode_len: int = 24) -> UtteranceResult:
    """Candidates (CTC top-``beam_width`` + Transformer greedy), their exact CTC and Transformer log-probabilities, and the
    reranker feature matrix, from the noisy input alone."""
    logp = backend.ctc_logprobs(token_ids, continuous)
    beam = ctc_prefix_beam_search(logp, beam_width=beam_width, blank=CTC_BLANK_ID, top_n=beam_width)
    ctc_cands = [Candidate(seq, ctc_sequence_logprob(logp, seq), sources=(f"ctc_beam_{k}",)) for k, (seq, _) in enumerate(beam)]
    tf_seq = tuple(backend.tf_greedy(token_ids, continuous, max_decode_len))
    tf_cand = Candidate(tf_seq, ctc_sequence_logprob(logp, tf_seq), sources=("transformer_greedy",))
    cands = merge_candidates(ctc_cands, [tf_cand])
    tin, tout = pad_targets([c.tokens for c in cands])
    tf_scores = sequence_logprobs_from_logprobs(backend.tf_logprobs(token_ids, continuous, tin), tout)
    for c, s in zip(cands, tf_scores):
        c.transformer_logprob = float(s)
    X = candidate_feature_matrix(cands, token_ids, continuous[:, 0], lm)
    return UtteranceResult(sample_id, template_id, cands, X, ctc_cands[0].tokens, tuple(ctc_greedy(logp)), tf_seq)


def label_candidates(result: UtteranceResult, target: np.ndarray) -> UtteranceResult:
    """Assign the reranker's training labels: 1 iff the candidate equals the clean sequence exactly. Uses ground truth, so it is
    called only on the split used to train/score the reranker and never inside :func:`generate`."""
    tgt = tuple(int(t) for t in target)
    result.labels = np.array([1 if c.tokens == tgt else 0 for c in result.candidates], dtype=np.int64)
    return result


def systems_from_results(results: list[UtteranceResult], reranker: RerankerBackend | None) -> dict[str, dict | None]:
    """Predictions of the four evaluated systems (plus a greedy-CTC extra) as ``{sample_id: [ids]}``.

    Systems whose ingredients are unavailable are ``None`` (reported as NOT TRAINED); nothing is substituted.
    """
    out: dict[str, dict | None] = {
        "bigru_ctc": {r.sample_id: list(r.ctc_top1) for r in results},
        "bigru_ctc_greedy": {r.sample_id: list(r.ctc_greedy) for r in results},
        "bigru_ctc_plus_transformer": {r.sample_id: list(pick_by_joint_score(r.candidates).tokens) for r in results}}
    out["full_ensemble"] = (None if reranker is None else
                            {r.sample_id: list(pick_by_reranker(r.candidates, r.features, reranker).tokens) for r in results})
    return out


# ------------------------------------------------------------------------------------------------ concrete backends
class TorchBackend(Backend):
    """PyTorch models. Both are put in eval mode (dropout off) and run under ``no_grad``."""

    def __init__(self, ctc_model, tf_model, device):
        import torch
        self.torch, self.device = torch, device
        self.ctc = ctc_model.to(device).eval() if ctc_model is not None else None
        self.tf = tf_model.to(device).eval() if tf_model is not None else None

    def _tensors(self, token_ids, continuous):
        t = self.torch
        return (t.from_numpy(np.ascontiguousarray(token_ids))[None].to(self.device),
                t.from_numpy(np.ascontiguousarray(continuous))[None].to(self.device))

    def ctc_logprobs(self, token_ids, continuous):
        with self.torch.no_grad():
            ids, cont = self._tensors(token_ids, continuous)
            logits = self.ctc(ids, cont, None)[0].double().cpu().numpy()
        return log_softmax(logits)

    def tf_logprobs(self, token_ids, continuous, tgt_in):
        t = self.torch
        with t.no_grad():
            ids, cont = self._tensors(token_ids, continuous)
            B = tgt_in.shape[0]
            lp = t.log_softmax(self.tf(ids.expand(B, -1), cont.expand(B, -1, -1), t.from_numpy(tgt_in).to(self.device)), dim=-1)
        return lp.double().cpu().numpy()

    def tf_greedy(self, token_ids, continuous, max_len):
        t = self.torch
        with t.no_grad():
            ids, cont = self._tensors(token_ids, continuous)
            memory = self.tf.encode(ids, cont, None)               # encoder runs once; only the decoder is repeated

            def step(tgt_in):
                logits = self.tf.decode(t.tensor([tgt_in], dtype=t.int64, device=self.device), memory, None)[0]
                return logits.double().cpu().numpy()               # argmax over logits == argmax over log-probs
            return transformer_greedy_decode(step, max_len)


class OnnxBackend(Backend):
    """ONNX Runtime sessions for the exported graphs (``isha_seq_bigru_ctc.onnx`` and ``isha_seq_transformer.onnx``)."""

    def __init__(self, model_dir: str | Path, providers=("CPUExecutionProvider",), sess_options=None):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        self.ctc_sess = ort.InferenceSession(str(model_dir / "isha_seq_bigru_ctc.onnx"), sess_options, providers=list(providers))
        self.tf_sess = ort.InferenceSession(str(model_dir / "isha_seq_transformer.onnx"), sess_options, providers=list(providers))

    def ctc_logprobs(self, token_ids, continuous):
        logits = self.ctc_sess.run(["logits"], {"token_ids": token_ids[None].astype(np.int64),
                                                "continuous": continuous[None].astype(np.float32)})[0][0]
        return log_softmax(logits.astype(np.float64))

    def tf_logprobs(self, token_ids, continuous, tgt_in):
        B = tgt_in.shape[0]
        feed = {"token_ids": np.repeat(token_ids[None].astype(np.int64), B, axis=0),
                "continuous": np.repeat(continuous[None].astype(np.float32), B, axis=0),
                "tgt_in": tgt_in.astype(np.int64)}
        return self.tf_sess.run(["log_probs"], feed)[0].astype(np.float64)
