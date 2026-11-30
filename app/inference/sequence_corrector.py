"""Phase 2 sequence correction wrapper with a guaranteed rule-based fallback.

Turns a noisy per-frame token stream (``label`` or ``None``/``"{nothing is predicted}"`` per frame) into a clean
sign sequence. Constructing a :class:`SequenceCorrector` never raises and never needs the Phase 2 models, so
``docker compose up`` cannot fail because of them.

Current state (honest): only the rule-based path (Baseline 1) is implemented. The neural path (BiGRU-CTC +
Transformer + reranker) has not been trained or exported yet. If its files are found anyway, the corrector still
reports ``mode == "rule_based"`` with ``fallback_reason == "neural_decoder_not_implemented"``; it never claims to
have used a model it did not run.

Known limitation of the rule-based path, by design: it collapses consecutive identical tokens, so an intended
``please please`` becomes ``please``. Separated repeats (``wait ... wait``) survive.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

REJECT_TOKEN = "{nothing is predicted}"
RULE_BASED = "rule_based"

REQUIRED_NEURAL_FILES = ("isha_seq_bigru_ctc.onnx", "isha_seq_reranker.json", "isha_seq_lm.json", "isha_seq_vocab.json")
TRANSFORMER_LAYOUTS = (("isha_seq_transformer.onnx",), ("isha_seq_transformer_enc.onnx", "isha_seq_transformer_dec.onnx"))

log = logging.getLogger("isha.sequence_corrector")


def rule_based_correct(tokens: Sequence) -> list[str]:
    """Baseline 1: drop rejected frames, then collapse consecutive identical tokens."""
    kept = [t for t in tokens if t is not None and t != REJECT_TOKEN]
    out: list[str] = []
    for t in kept:
        if not out or out[-1] != t:
            out.append(t)
    return out


@dataclass(frozen=True)
class CorrectionResult:
    tokens: list[str]
    mode: str
    fallback_reason: str | None = None


@dataclass
class CorrectorStatus:
    neural_available: bool = False
    mode: str = RULE_BASED
    reason: str | None = None
    missing_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"neural_available": self.neural_available, "mode": self.mode, "reason": self.reason,
                "missing_files": list(self.missing_files)}


class SequenceCorrector:
    def __init__(self, model_dir: str | Path | None = None):
        self.status = CorrectorStatus()
        try:
            self._inspect(Path(model_dir) if model_dir is not None else None)
        except Exception as exc:                       # defensive: construction must never fail
            log.warning("Sequence corrector inspection failed: %s", exc)
            self.status = CorrectorStatus(False, RULE_BASED, "inspection_error")

    def _inspect(self, model_dir: Path | None) -> None:
        if model_dir is None or not model_dir.is_dir():
            self.status = CorrectorStatus(False, RULE_BASED, "phase2_models_missing", list(REQUIRED_NEURAL_FILES))
            return
        missing = [f for f in REQUIRED_NEURAL_FILES if not (model_dir / f).is_file()]
        if not any(all((model_dir / f).is_file() for f in layout) for layout in TRANSFORMER_LAYOUTS):
            missing.append(" or ".join("+".join(l) for l in TRANSFORMER_LAYOUTS))
        if missing:
            self.status = CorrectorStatus(False, RULE_BASED, "phase2_models_missing", missing)
        else:
            self.status = CorrectorStatus(False, RULE_BASED, "neural_decoder_not_implemented")

    def correct(self, tokens: Sequence, timestamps: Sequence[float] | None = None,
                confidences: Sequence[float] | None = None) -> CorrectionResult:
        n = len(tokens)
        for name, seq in (("timestamps", timestamps), ("confidences", confidences)):
            if seq is not None and len(seq) != n:
                raise ValueError(f"{name} must have the same length as tokens")
        return CorrectionResult(rule_based_correct(tokens), self.status.mode, self.status.reason)
