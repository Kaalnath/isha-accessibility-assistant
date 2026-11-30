#!/usr/bin/env python3
"""Train, evaluate and export Isha's Phase 2 sequence-correction ensemble (BiGRU-CTC + tiny Transformer + reranker).

STATUS: authored where PyTorch / onnx / xgboost were NOT installed, so the torch stages (``smoke``, ``ctc``, ``transformer``,
``candidates``, ``evaluate``, ``export``) have never been executed by the author. The torch-free stages (``validate``,
``lm``) were run. ``--stage smoke`` is the first thing to run on a new machine: it asserts shapes, padding / causality
behaviour, agreement of ``torch.nn.CTCLoss`` with the NumPy reference, an overfit sanity check and an ONNX round trip, and it
refuses to continue if any of them fails. Nothing here fabricates metrics: a stage that did not run is reported NOT TRAINED.

Stages (each resumable; ``--resume`` skips finished stages and continues partial ones from the last checkpoint)::

    validate     verify labels/ONNX, dataset hashes, schema, splits; write models/isha_seq_vocab.json
    smoke        tiny end-to-end run in a scratch directory (never writes production artifacts)
    ctc          Stage A  BiGRU-CTC           (early stopping on validation WER)
    transformer  Stage B  tiny Transformer    (early stopping on validation greedy-decode WER)
    lm           Stage C  bigram/unigram LM   (train targets only)
    rerank       Stage C  candidates for the VALIDATION split -> reranker (XGBoost, or sklearn fallback)
    evaluate     four systems on test + fixtures (test is read here, and only here)
    export       ONNX export, onnx.checker, PyTorch-vs-ONNX parity, latency
    package      zip the training package and the produced artifacts
    all          validate, smoke, ctc, transformer, lm, rerank, evaluate, export, package

Examples::

    python training/train_seq_ensemble.py --stage validate --data-dir data/processed
    python training/train_seq_ensemble.py --stage smoke
    python training/train_seq_ensemble.py --stage all --resume --device auto

The data are SYNTHETIC; results say nothing about real webcam accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.seq_features import (BOS_ID, CTC_BLANK_ID, NUM_SIGNS, PAD_ID, load_vocabulary,  # noqa: E402
                                        vocabulary_contract)
from app.inference.seq_lm import BigramLM  # noqa: E402
import seq_data  # noqa: E402
import seq_decode as sd  # noqa: E402
import seq_evaluate as ev  # noqa: E402
import seq_pipeline as sp  # noqa: E402
from seq_batching import collate, curriculum_indices, length_bucketed_batches  # noqa: E402

STAGES = ("validate", "smoke", "ctc", "transformer", "lm", "rerank", "evaluate", "export", "package", "all")
ALL_ORDER = ("validate", "smoke", "ctc", "transformer", "lm", "rerank", "evaluate", "export", "package")


# ------------------------------------------------------------------------------------------------ plumbing
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--labels", type=Path, default=ROOT / "models" / "labels.json")
    ap.add_argument("--phase1-onnx", type=Path, default=ROOT / "models" / "isha_sign.onnx")
    ap.add_argument("--bundle-labels", type=Path, default=ROOT / "training" / "artifacts" / "isha_trained_model_bundle" / "class_labels.json")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models", help="where final artifacts are written")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work_seq", help="checkpoints, logs, candidate caches")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    ap.add_argument("--regenerate-data", action="store_true",
                    help="if the full splits are absent, regenerate them deterministically and verify the manifest hashes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs-ctc", type=int, default=30)
    ap.add_argument("--epochs-transformer", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5, help="early stopping patience (epochs without validation-WER improvement)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--curriculum-epochs", type=int, default=3)
    ap.add_argument("--val-decode-n", type=int, default=1000, help="validation utterances greedy-decoded per Transformer epoch")
    ap.add_argument("--beam-width", type=int, default=5)
    ap.add_argument("--max-decode-len", type=int, default=24)
    ap.add_argument("--max-train-examples", type=int, default=None, help="debug: use only the first N training examples")
    ap.add_argument("--max-records", type=int, default=None, help="debug: read only N records per split (disables the cache)")
    ap.add_argument("--reranker-backend", default="auto", choices=("auto", "xgboost", "sklearn"))
    ap.add_argument("--onnx-eval", action="store_true", help="also evaluate the exported ONNX system on test + fixtures")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)
    if args.reranker_backend == "sklearn":
        args.reranker_backend = "sklearn_hist_gradient_boosting"
    return args


def log_event(args, name: str, **kw) -> None:
    kw = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": name, **kw}
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with open(args.work_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def require_torch():
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch is not installed. Run in Colab, or `pip install -r training/requirements-colab.txt`.\n"
                         "The torch-free stages (validate, lm) work without it.")
    return torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def pick_device(name: str):
    torch = require_torch()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count()}
    for mod in ("numpy", "torch", "onnx", "onnxscript", "onnxruntime", "xgboost", "sklearn", "joblib"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["torch_cuda_build"] = torch.version.cuda
    except Exception:
        info["cuda_available"] = False
    return info


def record_runtime(args, stage: str, seconds: float, **extra) -> None:
    p = args.work_dir / "runtime.json"
    cur = json.loads(p.read_text()) if p.is_file() else {}
    cur[stage] = {"seconds": round(seconds, 1), **extra}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------ data
def ensure_dataset(args) -> Path:
    """Return a directory holding the four split files, optionally regenerating them (deterministic) and proving by SHA-256
    against the manifest in ``--data-dir`` that the regenerated files are the dataset that was generated originally."""
    need = [seq_data.SPLIT_FILES[n] for n in ("train", "validation", "test", "fixtures")]
    if all((args.data_dir / f).is_file() for f in need):
        return args.data_dir
    out = args.work_dir / "regenerated_data"
    marker = out / "verified_against_manifest.json"
    if marker.is_file() and all((out / f).is_file() for f in need):        # reuse an earlier, already verified regeneration
        return out
    if not args.regenerate_data:
        missing = [f for f in need if not (args.data_dir / f).is_file()]
        raise SystemExit(f"missing dataset files in {args.data_dir}: {missing}\n"
                         "Provide them, or re-run with --regenerate-data (deterministic; verified against the manifest hashes).")
    manifest = args.data_dir / "isha_seq_manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"cannot verify a regenerated dataset without {manifest}")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "training" / "generate_seq_dataset.py"), "--labels-path", str(args.labels), "--out-dir", str(out)]
    if args.phase1_onnx.is_file():
        cmd += ["--onnx-path", str(args.phase1_onnx)]
    print("regenerating the dataset:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    rep = seq_data.verify_manifest_hashes(out, manifest)
    if not rep["all_ok"]:
        raise SystemExit("regenerated files do NOT match the manifest hashes (different Python / library version?):\n"
                         + json.dumps(rep["files"], indent=1))
    marker.write_text(json.dumps({"manifest": str(manifest), "hashes_ok": f"{rep['n_ok']}/{rep['n_files']}",
                                  "verified": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    log_event(args, "dataset_regenerated_and_verified", hashes_ok=f"{rep['n_ok']}/{rep['n_files']}")
    return out


def load_all(args, vocab, data_dir: Path, names=("train", "validation", "test", "fixtures")) -> dict:
    out = {}
    for name in names:
        ls = seq_data.load_split(data_dir / seq_data.SPLIT_FILES[name], vocab, name, args.max_records, args.work_dir / "cache")
        if ls.rejected:
            raise SystemExit(f"{name}: {len(ls.rejected)} malformed records (first: {ls.rejected[0]}); run --stage validate")
        out[name] = ls.examples
    if args.max_train_examples:
        out["train"] = out["train"][:args.max_train_examples]
    return out


def to_torch(batch: dict, device) -> dict:
    import torch
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


def pooled_wer(preds: dict, examples) -> float:
    S = D = I = N = 0
    for e in examples:
        s, d, i = ev.edit_ops(e.target.tolist(), preds[e.sample_id])
        S, D, I, N = S + s, D + d, I + i, N + len(e.target)
    return 100.0 * (S + D + I) / max(1, N)


# ------------------------------------------------------------------------------------------------ checkpoints
def save_ckpt(path: Path, model, opt, sched, state: dict, args) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict() if opt else None,
                "scheduler": sched.state_dict() if sched else None, "state": state, "args": {k: str(v) for k, v in vars(args).items()}}, tmp)
    tmp.replace(path)                                    # atomic: an interrupted save never corrupts the last checkpoint


def load_ckpt(path: Path, model, opt=None, sched=None, device="cpu") -> dict:
    import torch
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"])
    if opt is not None and ck.get("optimizer"):
        opt.load_state_dict(ck["optimizer"])
    if sched is not None and ck.get("scheduler"):
        sched.load_state_dict(ck["scheduler"])
    return ck["state"]


# ------------------------------------------------------------------------------------------------ Stage A: BiGRU-CTC
def eval_ctc(model, examples, device, ctc_loss, bs: int):
    """Validation CTC loss and greedy-decoded WER. Eval mode, no grad, sorted batches (no shuffling)."""
    import torch
    model.eval()
    lengths = [e.num_frames for e in examples]
    order = np.argsort(lengths, kind="stable")
    preds, tot_loss, n = {}, 0.0, 0
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            exs = [examples[i] for i in idx]
            b = to_torch(collate(exs), device)
            logits = model(b["token_ids"], b["continuous"], b["lengths"])
            logp = torch.log_softmax(logits.float(), dim=-1)
            tot_loss += float(ctc_loss(logp.transpose(0, 1), b["targets"], b["lengths"], b["target_lengths"])) * len(exs)
            n += len(exs)
            best = logits.argmax(-1).cpu().numpy()
            for e, row in zip(exs, best):
                preds[e.sample_id] = sd.ctc_collapse(row[:e.num_frames], CTC_BLANK_ID)
    return tot_loss / max(1, n), pooled_wer(preds, examples)


def train_ctc(args, data, device, epochs: int, work: Path, tag: str = "ctc"):
    torch = require_torch()
    from torch import nn
    from seq_models import CTC_DEFAULTS, BiGRUCTC, count_parameters
    set_seed(args.seed)
    model = BiGRUCTC(**CTC_DEFAULTS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ctc_loss = nn.CTCLoss(blank=CTC_BLANK_ID, zero_infinity=True)
    last, best = work / f"{tag}_last.pt", work / f"{tag}_best.pt"
    state = {"epoch": 0, "best_wer": float("inf"), "best_epoch": -1, "bad": 0, "history": [], "seconds": 0.0, "done": False}
    if args.resume and last.is_file():
        state = load_ckpt(last, model, opt, sched, device)
        log_event(args, f"{tag}_resumed", epoch=state["epoch"], best_wer=state["best_wer"])
        if state.get("done"):
            load_ckpt(best, model, device=device)
            return model, state
    train_ex = data["train"]
    lengths = [e.num_frames for e in train_ex]
    log_event(args, f"{tag}_start", params=count_parameters(model), epochs=epochs, train=len(train_ex), device=str(device))
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + epoch)                       # per-epoch RNG => resumable and reproducible
        idx = curriculum_indices(lengths, epoch, args.curriculum_epochs)
        batches = length_bucketed_batches(lengths, idx, args.batch_size, rng)
        model.train()
        tot, n, skipped = 0.0, 0, 0
        for bi in batches:
            b = to_torch(collate([train_ex[i] for i in bi]), device)
            logits = model(b["token_ids"], b["continuous"], b["lengths"])
            logp = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)       # [T, B, 45]: softmax applied exactly once
            loss = ctc_loss(logp, b["targets"], b["lengths"], b["target_lengths"])
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += float(loss) * len(bi)
            n += len(bi)
        sched.step()
        val_loss, val_wer = eval_ctc(model, data["validation"], device, ctc_loss, args.eval_batch_size)
        secs = time.time() - t0
        state["seconds"] += secs
        rec = {"epoch": epoch + 1, "train_loss": round(tot / max(1, n), 4), "val_loss": round(val_loss, 4), "val_wer_pct": round(val_wer, 3),
               "lr": opt.param_groups[0]["lr"], "train_examples_this_epoch": n, "skipped_nonfinite_batches": skipped, "seconds": round(secs, 1)}
        state["history"].append(rec)
        log_event(args, f"{tag}_epoch", **rec)
        if val_wer < state["best_wer"] - 1e-9:
            state.update(best_wer=val_wer, best_epoch=epoch + 1, bad=0)
            save_ckpt(best, model, None, None, state, args)
        else:
            state["bad"] += 1
        state["epoch"] = epoch + 1
        stop = state["bad"] >= args.patience and epoch + 1 > args.curriculum_epochs      # never stop during the curriculum
        state["done"] = stop or epoch + 1 >= epochs
        save_ckpt(last, model, opt, sched, state, args)
        if stop:
            log_event(args, f"{tag}_early_stop", epoch=epoch + 1, best_epoch=state["best_epoch"], best_val_wer_pct=state["best_wer"])
            break
    load_ckpt(best, model, device=device)
    return model, state


# ------------------------------------------------------------------------------------------------ Stage B: Transformer
def tf_greedy_batch(model, batch: dict, max_len: int, device) -> list[list[int]]:
    """Batched greedy decoding with padding masks and a causal decoder. Only generated tokens are fed back (no ground truth)."""
    import torch
    with torch.no_grad():
        ids, cont, mask = batch["token_ids"], batch["continuous"], batch["src_pad_mask"]
        memory = model.encode(ids, cont, mask)
        B = ids.size(0)
        y = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        out = [[] for _ in range(B)]
        done = np.zeros(B, dtype=bool)
        for _ in range(max_len):
            logits = model.decode(y, memory, mask)[:, -1].float()
            logits[:, PAD_ID] = float("-inf")
            logits[:, BOS_ID] = float("-inf")
            nxt = logits.argmax(-1)
            nxt_np = nxt.cpu().numpy()
            for b in range(B):
                if not done[b]:
                    if nxt_np[b] == sd.EOS_ID:
                        done[b] = True
                    else:
                        out[b].append(int(nxt_np[b]))
            if done.all():
                break
            y = torch.cat([y, nxt[:, None]], dim=1)
    return out


def eval_transformer(model, examples, device, bs: int, max_len: int, decode_n: int):
    """Teacher-forced validation loss (no label smoothing) and greedy-decode WER on an evenly spaced subset."""
    import torch
    from torch import nn
    model.eval()
    ce = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    order = np.argsort([e.num_frames for e in examples], kind="stable")
    tot, ntok = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(order), bs):
            exs = [examples[i] for i in order[s:s + bs]]
            b = to_torch(collate(exs), device)
            logits = model(b["token_ids"], b["continuous"], b["tgt_in"], b["src_pad_mask"])
            tot += float(ce(logits.reshape(-1, logits.size(-1)).float(), b["tgt_out"].reshape(-1)))
            ntok += int((b["tgt_out"] != PAD_ID).sum())
    sel = [examples[i] for i in np.linspace(0, len(examples) - 1, min(decode_n, len(examples))).astype(int)]
    sel.sort(key=lambda e: e.num_frames)
    preds = {}
    for s in range(0, len(sel), bs):
        exs = sel[s:s + bs]
        b = to_torch(collate(exs, with_targets=False), device)
        for e, p in zip(exs, tf_greedy_batch(model, b, max_len, device)):
            preds[e.sample_id] = p
    return tot / max(1, ntok), pooled_wer(preds, sel)


def train_transformer(args, data, device, epochs: int, work: Path, tag: str = "transformer"):
    torch = require_torch()
    from torch import nn
    from seq_models import TRANSFORMER_DEFAULTS, TinySeq2Seq, count_parameters
    set_seed(args.seed)
    model = TinySeq2Seq(**TRANSFORMER_DEFAULTS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ce = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.05)
    last, best = work / f"{tag}_last.pt", work / f"{tag}_best.pt"
    state = {"epoch": 0, "best_wer": float("inf"), "best_epoch": -1, "bad": 0, "history": [], "seconds": 0.0, "done": False}
    if args.resume and last.is_file():
        state = load_ckpt(last, model, opt, sched, device)
        log_event(args, f"{tag}_resumed", epoch=state["epoch"], best_wer=state["best_wer"])
        if state.get("done"):
            load_ckpt(best, model, device=device)
            return model, state
    train_ex = data["train"]
    lengths = [e.num_frames for e in train_ex]
    log_event(args, f"{tag}_start", params=count_parameters(model), epochs=epochs, train=len(train_ex), device=str(device))
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + 1000 + epoch)
        idx = curriculum_indices(lengths, epoch, args.curriculum_epochs)
        model.train()
        tot, n = 0.0, 0
        for bi in length_bucketed_batches(lengths, idx, args.batch_size, rng):
            b = to_torch(collate([train_ex[i] for i in bi]), device)
            logits = model(b["token_ids"], b["continuous"], b["tgt_in"], b["src_pad_mask"])      # teacher forcing: tgt_in = [BOS] + y
            loss = ce(logits.reshape(-1, logits.size(-1)).float(), b["tgt_out"].reshape(-1))        # target = y + [EOS]; PAD ignored
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += float(loss) * len(bi)
            n += len(bi)
        sched.step()
        val_loss, val_wer = eval_transformer(model, data["validation"], device, args.eval_batch_size, args.max_decode_len, args.val_decode_n)
        secs = time.time() - t0
        state["seconds"] += secs
        rec = {"epoch": epoch + 1, "train_loss": round(tot / max(1, n), 4), "val_loss": round(val_loss, 4),
               "val_greedy_wer_pct": round(val_wer, 3), "lr": opt.param_groups[0]["lr"], "seconds": round(secs, 1)}
        state["history"].append(rec)
        log_event(args, f"{tag}_epoch", **rec)
        if val_wer < state["best_wer"] - 1e-9:
            state.update(best_wer=val_wer, best_epoch=epoch + 1, bad=0)
            save_ckpt(best, model, None, None, state, args)
        else:
            state["bad"] += 1
        state["epoch"] = epoch + 1
        stop = state["bad"] >= args.patience and epoch + 1 > args.curriculum_epochs
        state["done"] = stop or epoch + 1 >= epochs
        save_ckpt(last, model, opt, sched, state, args)
        if stop:
            log_event(args, f"{tag}_early_stop", epoch=epoch + 1, best_epoch=state["best_epoch"], best_val_wer_pct=state["best_wer"])
            break
    load_ckpt(best, model, device=device)
    return model, state


# ------------------------------------------------------------------------------------------------ candidates / reranker
def load_models(args, device):
    """Best checkpoints -> models, or ``None`` for a stage that was never trained."""
    from seq_models import CTC_DEFAULTS, TRANSFORMER_DEFAULTS, BiGRUCTC, TinySeq2Seq
    ckpt = args.work_dir / "ckpt"
    ctc = tf = None
    if (ckpt / "ctc_best.pt").is_file():
        ctc = BiGRUCTC(**CTC_DEFAULTS).to(device)
        load_ckpt(ckpt / "ctc_best.pt", ctc, device=device)
    if (ckpt / "transformer_best.pt").is_file():
        tf = TinySeq2Seq(**TRANSFORMER_DEFAULTS).to(device)
        load_ckpt(ckpt / "transformer_best.pt", tf, device=device)
    return ctc, tf


def generate_split(args, backend, examples, lm, with_labels: bool, cache: Path | None, desc: str):
    """Candidates for every example of a split (cached on disk). ``with_labels`` attaches 0/1 reranker labels AFTER generation."""
    import pickle
    if cache is not None and cache.is_file() and args.resume:
        with open(cache, "rb") as f:
            return pickle.load(f)
    t0, results = time.time(), []
    for i, e in enumerate(examples):
        r = sp.generate(backend, e.sample_id, e.template_id, e.token_ids, e.continuous, lm, args.beam_width, args.max_decode_len)
        results.append(sp.label_candidates(r, e.target) if with_labels else r)
        if (i + 1) % 500 == 0:
            print(f"  {desc}: {i + 1}/{len(examples)}  ({(time.time() - t0) / (i + 1) * 1000:.1f} ms/utterance)", flush=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    return results


def train_reranker(args, val_results, out_dir: Path):
    """Fit the reranker on candidates generated for the VALIDATION split (never on test). Returns ``(reranker|None, report)``."""
    from sklearn.model_selection import GroupKFold
    labels = [r.labels for r in val_results]
    report = {"fit_on": "validation split candidates (generated without ground truth; labels assigned afterwards)",
              "validity": sd.validity_report(labels), "params": sd.RERANKER_PARAMS}
    if not report["validity"]["enough_to_train"]:
        report["status"] = "NOT TRAINED: too few utterances with both correct and incorrect candidates"
        return None, report
    X = np.vstack([r.features for r in val_results])
    y = np.concatenate(labels)
    groups = np.concatenate([[r.template_id] * len(r.labels) for r in val_results])
    utt = np.concatenate([[i] * len(r.labels) for i, r in enumerate(val_results)])
    # Honest internal estimate: grouped K-fold on the validation split (no template appears in both fold halves).
    folds = GroupKFold(n_splits=5)
    exact_rr = exact_joint = 0
    for tr, te in folds.split(X, y, groups):
        m = sd.RerankerBackend.fit(X[tr], y[tr], args.reranker_backend)
        for u in np.unique(utt[te]):
            rows = te[utt[te] == u]
            r = val_results[int(u)]
            exact_rr += int(r.labels[int(np.argmax(m.score(X[rows])))])
            exact_joint += int(r.labels[int(np.argmax(X[rows][:, sd.CANDIDATE_FEATURES.index("joint_neural_score")]))])
    report["grouped_5fold_on_validation"] = {"exact_match_pct_reranker": round(100 * exact_rr / len(val_results), 2),
                                            "exact_match_pct_joint_score": round(100 * exact_joint / len(val_results), 2),
                                            "note": "validation-only estimate; the neural models were early-stopped on this split"}
    model = sd.RerankerBackend.fit(X, y, args.reranker_backend)
    report["backend"] = model.backend
    report["saved_to"] = model.save(out_dir)
    report["status"] = "trained"
    return model, report


# ------------------------------------------------------------------------------------------------ stages
def stage_validate(args) -> dict:
    t0 = time.time()
    vocab_check = seq_data.verify_vocabulary(args.labels, args.phase1_onnx, args.bundle_labels)
    vocab = load_vocabulary(args.labels)
    data_dir = ensure_dataset(args)
    report, _ = seq_data.dataset_report(data_dir, vocab, args.work_dir / "cache", args.max_records)
    report = {"vocabulary_check": vocab_check, **report, "data_dir": str(data_dir),
              "note": "synthetic data; not real-world accuracy evidence"}
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "dataset_validation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    contract = vocabulary_contract(vocab)
    (args.model_dir / "isha_seq_vocab.json").write_text(json.dumps(contract, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    bad = sum(s["rejected"] for s in report["splits"].values())
    if bad or not report.get("split_integrity", {"ok": True})["ok"] or not report.get("hashes", {"all_ok": True})["all_ok"]:
        raise SystemExit("dataset validation FAILED; see reports/dataset_validation.json")
    record_runtime(args, "validate", time.time() - t0)
    log_event(args, "validated", splits={n: s["accepted"] for n, s in report["splits"].items()}, data_dir=str(data_dir))
    return report


def stage_lm(args) -> None:
    t0 = time.time()
    import seq_lm
    data_dir = ensure_dataset(args)
    seq_lm.main(["--data-dir", str(data_dir), "--labels", str(args.labels), "--out", str(args.model_dir / "isha_seq_lm.json")])
    record_runtime(args, "lm", time.time() - t0)


def stage_rerank(args) -> None:
    t0 = time.time()
    device = pick_device(args.device)
    vocab = load_vocabulary(args.labels)
    data = load_all(args, vocab, ensure_dataset(args), ("validation",))
    ctc, tf = load_models(args, device)
    if ctc is None or tf is None:
        raise SystemExit("reranker needs both trained models (run the ctc and transformer stages first)")
    lm = BigramLM.load(args.model_dir / "isha_seq_lm.json")
    backend = sp.TorchBackend(ctc, tf, device)
    res = generate_split(args, backend, data["validation"], lm, True, args.work_dir / "cands_validation.pkl", "validation candidates")
    model, report = train_reranker(args, res, args.model_dir)
    (args.reports_dir / "reranker_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log_event(args, "reranker", status=report["status"], validity=report["validity"])
    record_runtime(args, "rerank", time.time() - t0)


def stage_evaluate(args) -> dict:
    t0 = time.time()
    device = pick_device(args.device)
    vocab = load_vocabulary(args.labels)
    data = load_all(args, vocab, ensure_dataset(args), ("test", "fixtures", "validation"))
    ctc, tf = load_models(args, device)
    lm = BigramLM.load(args.model_dir / "isha_seq_lm.json")
    rr_path = next((p for p in (args.model_dir / "isha_seq_reranker.json", args.model_dir / "isha_seq_reranker.sklearn.joblib") if p.is_file()), None)
    reranker = sd.RerankerBackend.load(rr_path) if rr_path else None
    splits = {"test": data["test"], "fixtures": data["fixtures"], "validation": data["validation"]}
    systems = {"baseline_1_rule_dedup": {k: ev.baseline_predictions(v) for k, v in splits.items()},
               "bigru_ctc": {}, "bigru_ctc_greedy": {}, "bigru_ctc_plus_transformer": {}, "full_ensemble": {}}
    if ctc is not None and tf is not None:
        backend = sp.TorchBackend(ctc, tf, device)
        for name, exs in splits.items():
            res = generate_split(args, backend, exs, lm, False, None, f"{name} candidates")      # NO labels at generation time
            for sysname, preds in sp.systems_from_results(res, reranker).items():
                systems[sysname][name] = preds
    elif ctc is not None:                                # Stage A alone can still be evaluated
        backend = sp.TorchBackend(ctc, None, device)
        for name, exs in splits.items():
            systems["bigru_ctc_greedy"][name] = {e.sample_id: sd.ctc_greedy(backend.ctc_logprobs(e.token_ids, e.continuous)) for e in exs}
    report = ev.build_report(systems, splits, vocab)
    report["environment"] = environment_info()
    report["reranker"] = {"file": str(rr_path) if rr_path else None}
    report["validation_split_note"] = ("The validation split was used for early stopping and to fit the reranker, so its numbers are "
                                       "optimistic for the neural systems; the test split and fixtures were not used for any decision.")
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "phase2b_eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = "\n\n".join(ev.format_markdown(report, s) for s in ("test", "fixtures", "validation")) + "\n\n" + ev.SYNTHETIC_NOTE + "\n"
    (args.reports_dir / "phase2b_eval.md").write_text(md, encoding="utf-8")
    fx = ev.format_fixture_text(report["fixtures"]["rows"])
    (args.reports_dir / "fixtures_side_by_side.txt").write_text(fx + "\n", encoding="utf-8")
    print(md)
    print(fx)
    record_runtime(args, "evaluate", time.time() - t0)
    return report


def stage_export(args) -> dict:
    import seq_export
    t0 = time.time()
    device = pick_device("cpu")                          # export and parity are done on CPU for a stable reference
    vocab = load_vocabulary(args.labels)
    data = load_all(args, vocab, ensure_dataset(args), ("test", "fixtures"))
    ctc, tf = load_models(args, device)
    if ctc is None or tf is None:
        raise SystemExit("export needs both trained models; no randomly initialised model is ever exported as a production artifact")
    lm = BigramLM.load(args.model_dir / "isha_seq_lm.json")
    rr_path = next((p for p in (args.model_dir / "isha_seq_reranker.json", args.model_dir / "isha_seq_reranker.sklearn.joblib") if p.is_file()), None)
    reranker = sd.RerankerBackend.load(rr_path) if rr_path else None
    report = seq_export.export_and_verify(args, ctc, tf, lm, reranker, data["test"], data["fixtures"], vocab)
    record_runtime(args, "export", time.time() - t0)
    return report


def stage_package(args) -> Path:
    import seq_export
    return seq_export.package_results(args)


def stage_smoke(args) -> dict:
    import seq_smoke
    t0 = time.time()
    report = seq_smoke.run(args)
    record_runtime(args, "smoke", time.time() - t0, passed=report["passed"])
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    (args.work_dir / "environment.json").write_text(json.dumps(environment_info(), indent=1) + "\n")
    stages = ALL_ORDER if args.stage == "all" else (args.stage,)
    for st in stages:
        print(f"\n===== stage: {st} =====", flush=True)
        t0 = time.time()
        if st == "validate":
            stage_validate(args)
        elif st == "smoke":
            stage_smoke(args)
        elif st in ("ctc", "transformer"):
            device = pick_device(args.device)
            data = load_all(args, load_vocabulary(args.labels), ensure_dataset(args), ("train", "validation"))
            ck = args.work_dir / "ckpt"
            if st == "ctc":
                _, state = train_ctc(args, data, device, args.epochs_ctc, ck)
            else:
                _, state = train_transformer(args, data, device, args.epochs_transformer, ck)
            record_runtime(args, st, time.time() - t0, best_epoch=state["best_epoch"], best_val_wer_pct=state["best_wer"],
                           epochs_run=state["epoch"], train_seconds=round(state["seconds"], 1), device=str(device))
        elif st == "lm":
            stage_lm(args)
        elif st == "rerank":
            stage_rerank(args)
        elif st == "evaluate":
            stage_evaluate(args)
        elif st == "export":
            stage_export(args)
        elif st == "package":
            stage_package(args)
        print(f"===== {st} finished in {time.time() - t0:.1f}s =====", flush=True)
    return 0


if __name__ == "__main__":
    import train_seq_ensemble as _m          # run as the imported module so pickled classes never reference __main__
    raise SystemExit(_m.main())
