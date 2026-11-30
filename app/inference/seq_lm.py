"""Smoothed bigram + unigram language model over sign sequences (Stage 3 prior). Pure Python, JSON-serialisable.

P(w | prev) = lam * P_bigram(w | prev) + (1 - lam) * P_unigram(w), each add-k smoothed.
Sequences are wrapped with <s> and </s>; ids 0..43 are signs.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

BOS, EOS = -1, -2          # sentence boundary markers (never sign ids)


class BigramLM:
    def __init__(self, n_signs: int, lam: float, k: float, unigram: dict, bigram: dict):
        self.n_signs, self.lam, self.k = n_signs, lam, k
        self.unigram = {int(a): int(b) for a, b in unigram.items()}                 # counts incl. EOS
        self.bigram = {int(p): {int(w): int(c) for w, c in d.items()} for p, d in bigram.items()}
        self._uni_total = sum(self.unigram.values())
        self._V = n_signs + 1                                                       # signs + </s>
        self._ctx_total = {p: sum(d.values()) for p, d in self.bigram.items()}

    @classmethod
    def fit(cls, sequences: Iterable[Sequence[int]], n_signs: int = 44, lam: float = 0.85, k: float = 0.1):
        uni, bi = Counter(), {}
        for seq in sequences:
            prev = BOS
            for w in list(seq) + [EOS]:
                uni[w] += 1
                bi.setdefault(prev, Counter())[w] += 1
                prev = w
        return cls(n_signs, lam, k, uni, bi)

    def _p(self, prev: int, w: int) -> float:
        p_uni = (self.unigram.get(w, 0) + self.k) / (self._uni_total + self.k * self._V)
        ctx = self.bigram.get(prev)
        p_bi = ((ctx.get(w, 0) if ctx else 0) + self.k) / (self._ctx_total.get(prev, 0) + self.k * self._V)
        return self.lam * p_bi + (1.0 - self.lam) * p_uni

    def logprob(self, seq: Sequence[int]) -> float:
        total, prev = 0.0, BOS
        for w in list(seq) + [EOS]:
            total += math.log(self._p(prev, w))
            prev = w
        return total

    def perplexity(self, sequences: Iterable[Sequence[int]]) -> float:
        lp = n = 0
        for s in sequences:
            lp += self.logprob(s); n += len(s) + 1
        return math.exp(-lp / n)

    def to_json(self) -> dict:
        return {"type": "bigram_unigram_interpolated", "n_signs": self.n_signs, "lam": self.lam, "k": self.k,
                "boundary": {"BOS": BOS, "EOS": EOS},
                "unigram": {str(a): b for a, b in sorted(self.unigram.items())},
                "bigram": {str(p): {str(w): c for w, c in sorted(d.items())} for p, d in sorted(self.bigram.items())}}

    @classmethod
    def from_json(cls, d: dict) -> "BigramLM":
        return cls(d["n_signs"], d["lam"], d["k"], d["unigram"], d["bigram"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BigramLM":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
