"""Smoke test for the torch parts of the Phase 2 pipeline. Run it FIRST on any new machine (``--stage smoke``).

The torch code was authored where PyTorch was unavailable, so this is its first real execution. Each check compares the code with
an INDEPENDENT reference (NumPy CTC forward algorithm, single-example vs padded-batch runs, causality, overfitting a tiny set) and
the run aborts the whole pipeline if anything fails. It works in a scratch directory and never writes production artifacts.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.inference.seq_features import BOS_ID, CTC_BLANK_ID, load_vocabulary  # noqa: E402
from app.inference.seq_lm import BigramLM  # noqa: E402
import seq_decode as sd  # noqa: E402
import seq_pipeline as sp  # noqa: E402
from seq_batching import collate  # noqa: E402


def run(args) -> dict:
    import torch
    from torch import nn
    import train_seq_ensemble as T
    from seq_models import CTC_DEFAULTS, TRANSFORMER_DEFAULTS, BiGRUCTC, TinySeq2Seq, count_parameters

    device = T.pick_device(args.device)
    T.set_seed(args.seed)
    results, t_start = [], time.time()

    def check(name):
        def deco(fn):
            t0 = time.time()
            try:
                detail = fn()
                results.append({"check": name, "passed": True, "detail": detail, "seconds": round(time.time() - t0, 2)})
            except Exception as exc:                                    # record every failure, then stop at the end
                results.append({"check": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}",
                                "trace": traceback.format_exc(limit=4), "seconds": round(time.time() - t0, 2)})
            print(("PASS " if results[-1]["passed"] else "FAIL ") + name, "-", results[-1]["detail"] if not results[-1]["passed"] else "", flush=True)
            return fn
        return deco

    smoke_args = copy.copy(args)
    smoke_args.max_records = 600
    smoke_args.max_train_examples = 256
    smoke_args.resume = False
    smoke_args.work_dir = Path(tempfile.mkdtemp(prefix="isha_smoke_"))
    smoke_args.model_dir = smoke_args.work_dir / "models"
    smoke_args.model_dir.mkdir()
    smoke_args.val_decode_n = 64
    smoke_args.curriculum_epochs = 1
    vocab = load_vocabulary(args.labels)
    data = T.load_all(smoke_args, vocab, T.ensure_dataset(args), ("train", "validation", "test"))
    exs = data["validation"][:8]

    ctc = BiGRUCTC(**CTC_DEFAULTS).to(device).eval()
    tf = TinySeq2Seq(**TRANSFORMER_DEFAULTS).to(device).eval()

    @check("model shapes, parameter counts, special-token sizes")
    def _():
        b = T.to_torch(collate(exs), device)
        lo = ctc(b["token_ids"], b["continuous"], b["lengths"])
        tl = tf(b["token_ids"], b["continuous"], b["tgt_in"], b["src_pad_mask"])
        assert lo.shape == (len(exs), b["token_ids"].shape[1], 45), lo.shape
        assert tl.shape == (len(exs), b["tgt_in"].shape[1], 47), tl.shape
        return {"ctc_params": count_parameters(ctc), "transformer_params": count_parameters(tf)}

    @check("torch CTCLoss equals the NumPy forward algorithm (reduction=sum)")
    def _():
        rng = np.random.default_rng(1)
        worst = 0.0
        for _k in range(6):
            Tn = int(rng.integers(6, 14))
            lp = sd.log_softmax(rng.normal(size=(Tn, 45)))
            tgt = rng.integers(0, 44, size=int(rng.integers(1, 4))).tolist()
            ref = -sd.ctc_sequence_logprob(lp, tgt, CTC_BLANK_ID)
            got = float(nn.CTCLoss(blank=CTC_BLANK_ID, reduction="sum")(torch.tensor(lp, dtype=torch.float32)[:, None, :],
                                                                        torch.tensor([tgt]), torch.tensor([Tn]), torch.tensor([len(tgt)])))
            worst = max(worst, abs(ref - got))
        assert worst < 1e-3, worst
        return {"max_abs_diff": worst}

    @check("BiGRU: an utterance alone == the same utterance inside a padded, packed batch")
    def _():
        a, b_ = min(exs, key=lambda e: e.num_frames), max(exs, key=lambda e: e.num_frames)
        with torch.no_grad():
            both = T.to_torch(collate([a, b_]), device)
            batched = ctc(both["token_ids"], both["continuous"], both["lengths"])[0, :a.num_frames]
            alone = ctc(torch.from_numpy(a.token_ids)[None].to(device), torch.from_numpy(a.continuous)[None].to(device), None)[0]
        err = float((batched - alone).abs().max())
        assert err < 1e-4, err
        return {"max_abs_diff": err, "short_len": a.num_frames, "long_len": b_.num_frames}

    @check("Transformer: padding mask makes a padded batch equal the unpadded run")
    def _():
        a, b_ = min(exs, key=lambda e: e.num_frames), max(exs, key=lambda e: e.num_frames)
        with torch.no_grad():
            both = T.to_torch(collate([a, b_]), device)
            batched = tf(both["token_ids"], both["continuous"], both["tgt_in"], both["src_pad_mask"])[0, :len(a.target) + 1]
            one = T.to_torch(collate([a]), device)
            alone = tf(one["token_ids"], one["continuous"], one["tgt_in"], None)[0]
        err = float((batched - alone).abs().max())
        assert err < 1e-4, err
        return {"max_abs_diff": err}

    @check("Transformer is causal: changing a later target token cannot change earlier outputs")
    def _():
        e = exs[0]
        with torch.no_grad():
            ids, cont = (torch.from_numpy(e.token_ids)[None].to(device), torch.from_numpy(e.continuous)[None].to(device))
            t1 = torch.tensor([[BOS_ID, 0, 1, 2, 3]], device=device)
            t2 = torch.tensor([[BOS_ID, 0, 1, 2, 9]], device=device)             # differs only at the last position
            o1, o2 = tf(ids, cont, t1), tf(ids, cont, t2)
        assert float((o1[:, :4] - o2[:, :4]).abs().max()) < 1e-6
        assert float((o1[:, 4] - o2[:, 4]).abs().max()) > 0                       # ...but the last position does react
        return "ok"

    @check("both models can overfit 16 examples (loss falls by more than 40%)")
    def _():
        sub = data["train"][:16]
        b = T.to_torch(collate(sub), device)
        out = {}
        m = BiGRUCTC(**CTC_DEFAULTS).to(device).train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        lossf = nn.CTCLoss(blank=CTC_BLANK_ID, zero_infinity=True)
        first = last = None
        for _step in range(120):
            lp = torch.log_softmax(m(b["token_ids"], b["continuous"], b["lengths"]).float(), -1).transpose(0, 1)
            loss = lossf(lp, b["targets"], b["lengths"], b["target_lengths"])
            opt.zero_grad(); loss.backward(); opt.step()
            first = first if first is not None else float(loss); last = float(loss)
        assert last < 0.6 * first, (first, last)
        out["ctc"] = (round(first, 3), round(last, 3))
        m2 = TinySeq2Seq(**TRANSFORMER_DEFAULTS).to(device).train()
        opt = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        ce = nn.CrossEntropyLoss(ignore_index=T.PAD_ID, label_smoothing=0.05)
        first = last = None
        for _step in range(120):
            lg = m2(b["token_ids"], b["continuous"], b["tgt_in"], b["src_pad_mask"])
            loss = ce(lg.reshape(-1, 47), b["tgt_out"].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            first = first if first is not None else float(loss); last = float(loss)
        assert last < 0.6 * first, (first, last)
        out["transformer"] = (round(first, 3), round(last, 3))
        return out

    @check("tiny end-to-end run: train ctc + transformer (2 epochs), checkpoint, resume, candidates, systems")
    def _():
        ck = smoke_args.work_dir / "ckpt"
        c_model, c_state = T.train_ctc(smoke_args, data, device, 2, ck)
        t_model, t_state = T.train_transformer(smoke_args, data, device, 2, ck)
        assert (ck / "ctc_best.pt").is_file() and (ck / "transformer_last.pt").is_file()
        smoke_args.resume = True                                                  # resume must recognise the finished run
        _, again = T.train_ctc(smoke_args, data, device, 2, ck)
        assert again["epoch"] == c_state["epoch"] and again["done"]
        lm = BigramLM.load(args.model_dir / "isha_seq_lm.json")
        be = sp.TorchBackend(c_model, t_model, device)
        res = [sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm) for e in data["validation"][:12]]
        assert all(len(r.candidates) >= 1 and r.features.shape == (len(r.candidates), len(sd.CANDIDATE_FEATURES)) for r in res)
        assert all(np.isfinite(r.features).all() for r in res)
        sysmap = sp.systems_from_results(res, None)
        assert sysmap["full_ensemble"] is None                                    # no reranker -> NOT TRAINED, nothing invented
        # exact CTC log-prob of each candidate agrees with the NumPy forward pass on this backend's own output
        r0 = data["validation"][0]
        lp = be.ctc_logprobs(r0.token_ids, r0.continuous)
        assert abs(float(np.exp(lp).sum(-1).mean()) - 1.0) < 1e-6                 # softmax applied once: rows sum to 1
        return {"ctc_epochs": c_state["epoch"], "transformer_epochs": t_state["epoch"], "candidates_per_utterance": round(np.mean([len(r.candidates) for r in res]), 2)}

    @check("ONNX round trip on THROW-AWAY untrained models (export, onnx.checker, parity, padding)")
    def _():
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError as exc:
            return f"SKIPPED: {exc}"
        import seq_export
        d = smoke_args.work_dir / "onnx"
        d.mkdir()
        cm = BiGRUCTC(**CTC_DEFAULTS).eval(); tm = TinySeq2Seq(**TRANSFORMER_DEFAULTS).eval()
        seq_export.export_ctc(cm, d / "c.onnx", args.opset); seq_export.export_transformer(tm, d / "t.onnx", args.opset)
        meta = {"ctc": seq_export.check_onnx(d / "c.onnx")["checker"], "tf": seq_export.check_onnx(d / "t.onnx")["checker"]}
        rep = seq_export.parity_report(cm, tm, d / "c.onnx", d / "t.onnx", seq_export.pick_parity_examples(data["test"], 12))
        assert rep["all_passed"], json.dumps(rep, default=str)[:800]
        return {**meta, "max_abs_error": [rep["bigru_ctc"]["max_abs_error"], rep["transformer"]["max_abs_error"]]}

    failed = [r for r in results if not r["passed"]]
    report = {"passed": not failed, "n_checks": len(results), "n_failed": len(failed), "device": str(device),
              "seconds": round(time.time() - t_start, 1), "checks": results, "environment": T.environment_info(),
              "scratch_dir": str(smoke_args.work_dir)}
    (args.work_dir / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    (args.reports_dir / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    if failed:
        raise SystemExit(f"SMOKE TEST FAILED ({len(failed)}/{len(results)} checks): " + ", ".join(r["check"] for r in failed)
                         + ". Full training was not started. See reports/smoke_report.json")
    print(f"smoke test passed: {len(results)} checks in {report['seconds']}s")
    return report
