#!/usr/bin/env python3
"""Stub-torch smoke: import and drive the torch modules against a FAKE ``torch`` (``nn.Module`` is a real class; every tensor op is
a MagicMock). It catches typos, wrong attribute names and bad plumbing in OUR code. It does NOT run any real tensor math and says
nothing about shapes, gradients, ONNX export or numerical behaviour; only ``training/seq_smoke.py`` on real PyTorch does."""
import sys, types
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
if "torch" in sys.modules or __import__("importlib").util.find_spec("torch"):
    raise SystemExit("real torch is installed: run training/train_seq_ensemble.py --stage smoke instead")

class Module:
    def __init__(self, *a, **k): self._buffers = {}
    def register_buffer(self, name, value, persistent=True): setattr(self, name, value)
    def parameters(self): return iter([MagicMock(numel=lambda: 10, requires_grad=True)])
    def eval(self): return self
    def train(self): return self
    def to(self, *a, **k): return self
    def cpu(self): return self
    def __call__(self, *a, **k): return self.forward(*a, **k)
class ModuleList(list):
    pass
torch = MagicMock(name="torch"); nn = MagicMock(name="torch.nn")
nn.Module, nn.ModuleList = Module, ModuleList
torch.nn = nn
class Tensorish:                                  # a plain fake tensor: any attribute, call, index or operator returns another fake
    def __getattr__(self, name): return Tensorish()
    def __call__(self, *a, **k): return Tensorish()
    def __getitem__(self, key): return Tensorish()
    def __iter__(self): return iter([Tensorish(), Tensorish()])
    def __gt__(self, o): return Tensorish()
    def __mul__(self, o): return Tensorish()
    __rmul__ = __add__ = __radd__ = __truediv__ = __matmul__ = __mul__
torch.arange.return_value = Tensorish()
nn.GRU.return_value = MagicMock(return_value=(MagicMock(), MagicMock()))          # gru(x) -> (output, hidden)
nn.utils.rnn.pad_packed_sequence.return_value = (MagicMock(), MagicMock())
for name, mod in (("torch", torch), ("torch.nn", nn), ("torch.nn.utils", nn.utils), ("torch.nn.utils.rnn", nn.utils.rnn)):
    sys.modules[name] = mod

import seq_models as M
ctc = M.BiGRUCTC(**M.CTC_DEFAULTS); tf = M.TinySeq2Seq(**M.TRANSFORMER_DEFAULTS)
ids, cont, lens, tin, mask = (MagicMock() for _ in range(5))
for label, fn in (("BiGRUCTC.forward (packed)", lambda: ctc(ids, cont, lens)), ("BiGRUCTC.forward (unpacked)", lambda: ctc(ids, cont, None)),
                  ("TinySeq2Seq.forward", lambda: tf(ids, cont, tin, mask)), ("TinySeq2Seq.encode", lambda: tf.encode(ids, cont, None)),
                  ("CTCOnnxWrapper", lambda: M.CTCOnnxWrapper(ctc)(ids, cont)),
                  ("TransformerScoreOnnxWrapper", lambda: M.TransformerScoreOnnxWrapper(tf)(ids, cont, tin)),
                  ("count_parameters", lambda: M.count_parameters(ctc))):
    fn(); print("ran:", label)
import train_seq_ensemble, seq_smoke, seq_export                 # module-level code of the torch-using modules imports cleanly
print("imported: train_seq_ensemble, seq_smoke, seq_export")
a = train_seq_ensemble.parse_args(["--stage", "smoke"]); print("parse_args ok; defaults:", a.seed, a.epochs_ctc, a.batch_size, a.lr, a.beam_width)
print("stub-torch smoke OK (typo/plumbing check only; NO real torch executed)")
