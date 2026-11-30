"""PyTorch models for the Phase 2 sequence-correction ensemble.

STATUS: authored without PyTorch available in the build environment, so this file has NOT been executed there. It was
checked statically (syntax, undefined names) only. The Colab notebook's smoke test is the first real execution and it
asserts shapes, padding behaviour and CTC-loss agreement with the NumPy reference before any training starts.

Both models consume the shared per-frame input (``seq_features``): a learned 32-d token embedding concatenated with the 7
continuous features (39 dims), projected to 96 with LayerNorm + GELU.

* :class:`BiGRUCTC`  - 2-layer bidirectional GRU, hidden 96 per direction, dropout 0.15, head ``Linear(192, 45)``
  (0..43 signs, 44 = CTC blank).
* :class:`TinySeq2Seq` - encoder/decoder Transformer, d_model 96, 4 heads, 2+2 layers, feed-forward 192, dropout 0.1,
  sinusoidal positions, vocabulary 47 (0..43 signs, 44 = <pad>, 45 = <bos>, 46 = <eos>).

The attention is written with plain ``Linear`` / ``softmax`` / additive masks on purpose: ``nn.TransformerEncoder`` fast paths
and nested tensors are a frequent source of ONNX-export problems, and every op here has a stable ONNX mapping.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.inference.seq_features import (CTC_OUTPUT_SIZE, INPUT_VOCAB_SIZE, NUM_CONTINUOUS, PAD_ID,  # noqa: E402
                                         TRANSFORMER_VOCAB_SIZE)

MAX_POSITIONS = 1024          # matches seq_data.MAX_FRAMES
NEG = -1e9                    # additive mask value (finite, so a fully masked row cannot produce NaN)

CTC_DEFAULTS = dict(embed_dim=32, d_in=96, hidden=96, layers=2, dropout=0.15)
TRANSFORMER_DEFAULTS = dict(d_model=96, nhead=4, enc_layers=2, dec_layers=2, ff=192, dropout=0.1)


class FrameInput(nn.Module):
    """``token_ids [B,T]`` + ``continuous [B,T,7]`` -> ``[B,T,d_out]`` (Embedding(45,32) ++ 7 features -> Linear -> LN -> GELU)."""

    def __init__(self, d_out: int = 96, embed_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(INPUT_VOCAB_SIZE, embed_dim)
        self.proj = nn.Linear(embed_dim + NUM_CONTINUOUS, d_out)       # 32 + 7 = 39 -> 96
        self.norm = nn.LayerNorm(d_out)
        self.act = nn.GELU()

    def forward(self, token_ids: torch.Tensor, continuous: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.embed(token_ids), continuous], dim=-1)
        return self.act(self.norm(self.proj(x)))


class BiGRUCTC(nn.Module):
    """Stage A. ``forward`` returns RAW LOGITS ``[B, T, 45]``; callers apply ``log_softmax`` exactly once."""

    def __init__(self, embed_dim=32, d_in=96, hidden=96, layers=2, dropout=0.15):
        super().__init__()
        self.inp = FrameInput(d_in, embed_dim)
        self.gru = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Linear(2 * hidden, CTC_OUTPUT_SIZE)

    def forward(self, token_ids, continuous, lengths=None):
        x = self.inp(token_ids, continuous)
        if lengths is not None:
            # Packing makes the backward direction start at each sequence's true end, so padding cannot leak into it.
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        else:
            out, _ = self.gru(x)
        return self.head(out)


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = MAX_POSITIONS):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        assert d_model % nhead == 0
        self.h, self.dh = nhead, d_model // nhead
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, kv_in, add_mask=None):
        B = q_in.size(0)
        q = self.q(q_in).view(B, -1, self.h, self.dh).transpose(1, 2)           # [B,h,Tq,dh]
        k = self.k(kv_in).view(B, -1, self.h, self.dh).transpose(1, 2)
        v = self.v(kv_in).view(B, -1, self.h, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)      # [B,h,Tq,Tk]
        if add_mask is not None:
            scores = scores + add_mask
        att = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, -1, self.h * self.dh)
        return self.o(out)


def _ffn(d_model: int, ff: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_model, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ff, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff = _ffn(d_model, ff, dropout)
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.n1(x + self.drop(self.attn(x, x, mask)))
        return self.n2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff = _ffn(d_model, ff, dropout)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, causal_mask, cross_mask):
        y = self.n1(y + self.drop(self.self_attn(y, y, causal_mask)))
        y = self.n2(y + self.drop(self.cross_attn(y, memory, cross_mask)))
        return self.n3(y + self.drop(self.ff(y)))


class TinySeq2Seq(nn.Module):
    """Stage B. ``forward(token_ids, continuous, tgt_in)`` -> logits ``[B, T_tgt, 47]``.

    Teacher forcing: ``tgt_in = [BOS] + y``. The decoder is causal, so position ``t`` sees only ``tgt_in[:t+1]`` and predicts
    ``tgt_out[t]`` (``y[t]`` or ``<eos>``). At inference the decoder is fed only tokens it generated itself.
    ``src_pad_mask`` (True = padding) is optional; without it all source frames are attended to.
    """

    def __init__(self, d_model=96, nhead=4, enc_layers=2, dec_layers=2, ff=192, dropout=0.1):
        super().__init__()
        self.src_in = FrameInput(d_model)
        self.pe = SinusoidalPE(d_model)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(EncoderLayer(d_model, nhead, ff, dropout) for _ in range(enc_layers))
        self.tgt_embed = nn.Embedding(TRANSFORMER_VOCAB_SIZE, d_model, padding_idx=PAD_ID)
        self.decoder = nn.ModuleList(DecoderLayer(d_model, nhead, ff, dropout) for _ in range(dec_layers))
        self.out = nn.Linear(d_model, TRANSFORMER_VOCAB_SIZE)

    @staticmethod
    def _src_mask(src_pad_mask):
        return None if src_pad_mask is None else src_pad_mask[:, None, None, :].to(torch.float32) * NEG

    def encode(self, token_ids, continuous, src_pad_mask=None):
        x = self.drop(self.pe(self.src_in(token_ids, continuous)))
        mask = self._src_mask(src_pad_mask)
        for layer in self.encoder:
            x = layer(x, mask)
        return x

    def decode(self, tgt_in, memory, src_pad_mask=None):
        T = tgt_in.size(1)
        idx = torch.arange(T, device=tgt_in.device)
        causal = (idx[None, :] > idx[:, None]).to(torch.float32)[None, None] * NEG      # [1,1,T,T]: block future positions
        y = self.drop(self.pe(self.tgt_embed(tgt_in)))
        cross = self._src_mask(src_pad_mask)
        for layer in self.decoder:
            y = layer(y, memory, causal, cross)
        return self.out(y)

    def forward(self, token_ids, continuous, tgt_in, src_pad_mask=None):
        return self.decode(tgt_in, self.encode(token_ids, continuous, src_pad_mask), src_pad_mask)


class CTCOnnxWrapper(nn.Module):
    """ONNX graph: ``(token_ids [B,T] int64, continuous [B,T,7] float32) -> logits [B,T,45]``. One unpadded utterance per call
    in production (batch > 1 is supported only for equal-length rows, because the graph has no packing)."""

    def __init__(self, model: BiGRUCTC):
        super().__init__()
        self.model = model

    def forward(self, token_ids, continuous):
        return self.model(token_ids, continuous, None)


class TransformerScoreOnnxWrapper(nn.Module):
    """ONNX scoring graph: ``(token_ids, continuous, tgt_in [B,L] int64) -> log_probs [B,L,47]`` (log-softmax applied ONCE here).
    ``log P(y|x) = sum_t log_probs[t, tgt_out[t]]`` over non-pad positions. Right-padded ``tgt_in`` rows are exact because the
    decoder is causal."""

    def __init__(self, model: TinySeq2Seq):
        super().__init__()
        self.model = model

    def forward(self, token_ids, continuous, tgt_in):
        return torch.log_softmax(self.model(token_ids, continuous, tgt_in, None), dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
