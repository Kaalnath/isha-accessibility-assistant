"""ONNX export, verification, latency measurement and packaging for the Phase 2 ensemble.

STATUS: authored without torch / onnx installed, so this module has not been executed by the author. ``--stage smoke``
exercises the export path on throw-away untrained models first; ``--stage export`` refuses to export anything that was not
trained (no randomly initialised model is ever written as a production artifact).

Exported graphs
---------------
``models/isha_seq_bigru_ctc.onnx``    ``(token_ids [B,T] int64, continuous [B,T,7] float32) -> logits [B,T,45]``
    Dynamic batch and time axes. No packing in the graph: production runs ONE unpadded utterance per call, and a batch is
    exact only for equal-length rows (padding would change the backward GRU's initial state).
``models/isha_seq_transformer.onnx``  ``(token_ids, continuous, tgt_in [B,L] int64) -> log_probs [B,L,47]``
    A single teacher-forcing SCORING graph (log-softmax applied once inside). ``log P(y|x) = sum_t log_probs[t, tgt_out[t]]``.
    Greedy decoding calls it repeatedly (the encoder is recomputed per step; fine at these sizes). Right-padded ``tgt_in``
    rows are exact because the decoder is causal.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.inference.seq_features import BOS_ID, EOS_ID, PAD_ID, TRANSFORMER_VOCAB_SIZE  # noqa: E402
import seq_decode as sd  # noqa: E402
import seq_evaluate as ev  # noqa: E402
import seq_pipeline as sp  # noqa: E402

RTOL, ATOL = 1e-3, 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ export
def _export(wrapper, args_tuple, path: Path, input_names, output_names, dynamic_axes, opset: int) -> None:
    import torch
    kw = dict(input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes, opset_version=opset,
              do_constant_folding=True)
    wrapper.eval()
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, args_tuple, str(path), dynamo=False, **kw)      # the stable TorchScript-based exporter
        except TypeError:                                                              # older PyTorch without the ``dynamo`` flag
            torch.onnx.export(wrapper, args_tuple, str(path), **kw)


def export_ctc(model, path: Path, opset: int = 17) -> None:
    import torch
    from seq_models import CTCOnnxWrapper
    model = model.cpu().eval()
    ids, cont = torch.randint(0, 45, (2, 17)), torch.rand(2, 17, 7)
    _export(CTCOnnxWrapper(model), (ids, cont), path, ["token_ids", "continuous"], ["logits"],
            {"token_ids": {0: "batch", 1: "time"}, "continuous": {0: "batch", 1: "time"}, "logits": {0: "batch", 1: "time"}}, opset)


def export_transformer(model, path: Path, opset: int = 17) -> None:
    import torch
    from seq_models import TransformerScoreOnnxWrapper
    model = model.cpu().eval()
    ids, cont, tin = torch.randint(0, 45, (2, 17)), torch.rand(2, 17, 7), torch.randint(0, 44, (2, 5))
    _export(TransformerScoreOnnxWrapper(model), (ids, cont, tin), path, ["token_ids", "continuous", "tgt_in"], ["log_probs"],
            {"token_ids": {0: "batch", 1: "src_len"}, "continuous": {0: "batch", 1: "src_len"}, "tgt_in": {0: "batch", 1: "tgt_len"},
             "log_probs": {0: "batch", 1: "tgt_len"}}, opset)


def check_onnx(path: Path) -> dict:
    """``onnx.checker.check_model`` plus basic metadata. Raises if the model is invalid."""
    import onnx
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    return {"checker": "passed", "opset": [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0],
            "inputs": [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
            "outputs": [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output],
            "bytes": path.stat().st_size, "sha256": sha256(path)}


# ------------------------------------------------------------------------------------------------ parity
def pick_parity_examples(examples, n: int = 50):
    """``n`` held-out examples spread evenly over the length distribution (short and long streams both covered)."""
    order = sorted(range(len(examples)), key=lambda i: examples[i].num_frames)
    return [examples[order[i]] for i in np.linspace(0, len(order) - 1, min(n, len(order))).astype(int)]


def _cmp(a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
    return bool(np.allclose(a, b, rtol=RTOL, atol=ATOL)), float(np.max(np.abs(a - b))) if a.size else 0.0


def parity_report(ctc_model, tf_model, ctc_path: Path, tf_path: Path, examples) -> dict:
    """PyTorch vs ONNX Runtime on held-out inputs, plus padding / special-token / dynamic-axis behaviour."""
    import onnxruntime as ort
    import torch
    ctc_sess = ort.InferenceSession(str(ctc_path), providers=["CPUExecutionProvider"])
    tf_sess = ort.InferenceSession(str(tf_path), providers=["CPUExecutionProvider"])
    ctc_model, tf_model = ctc_model.cpu().eval(), tf_model.cpu().eval()
    rep = {"tolerance": {"rtol": RTOL, "atol": ATOL}, "n_inputs": len(examples)}

    c_ok, c_err, shapes = [], [], set()
    for e in examples:
        ids, cont = e.token_ids[None], e.continuous[None]
        with torch.no_grad():
            ref = ctc_model(torch.from_numpy(ids), torch.from_numpy(cont), None).numpy()
        got = ctc_sess.run(["logits"], {"token_ids": ids, "continuous": cont})[0]
        ok, err = _cmp(ref, got)
        c_ok.append(ok); c_err.append(err); shapes.add(tuple(got.shape[1:]) == (e.num_frames, 45))
    rep["bigru_ctc"] = {"all_close": all(c_ok), "passed": int(sum(c_ok)), "max_abs_error": max(c_err), "output_shape_is_[1,T,45]_for_every_input": shapes == {True}}

    t_ok, t_err = [], []
    for e in examples:
        tin = np.concatenate([[BOS_ID], e.target])[None].astype(np.int64)          # teacher-forced scoring of the true target
        feed = {"token_ids": e.token_ids[None], "continuous": e.continuous[None], "tgt_in": tin}
        with torch.no_grad():
            ref = torch.log_softmax(tf_model(torch.from_numpy(feed["token_ids"]), torch.from_numpy(feed["continuous"]),
                                             torch.from_numpy(tin), None), dim=-1).numpy()
        got = tf_sess.run(["log_probs"], feed)[0]
        ok, err = _cmp(ref, got)
        t_ok.append(ok and got.shape[-1] == TRANSFORMER_VOCAB_SIZE); t_err.append(err)
    rep["transformer"] = {"all_close": all(t_ok), "passed": int(sum(t_ok)), "max_abs_error": max(t_err), "vocab_size": TRANSFORMER_VOCAB_SIZE}

    # dynamic axes: very short and very long streams, and batch > 1 with equal lengths
    checks = {}
    for T in (1, 2, 222, 600):
        ids = np.random.default_rng(T).integers(0, 45, (1, T)).astype(np.int64)
        cont = np.random.default_rng(T).random((1, T, 7)).astype(np.float32)
        with torch.no_grad():
            ref = ctc_model(torch.from_numpy(ids), torch.from_numpy(cont), None).numpy()
        got = ctc_sess.run(["logits"], {"token_ids": ids, "continuous": cont})[0]
        checks[f"ctc_T={T}"] = _cmp(ref, got)[0] and got.shape == (1, T, 45)
    same = [e for e in examples if e.num_frames == examples[len(examples) // 2].num_frames][:3] or [examples[0]]
    ids = np.stack([e.token_ids for e in same]); cont = np.stack([e.continuous for e in same])
    batched = ctc_sess.run(["logits"], {"token_ids": ids, "continuous": cont})[0]
    rows = np.concatenate([ctc_sess.run(["logits"], {"token_ids": ids[i:i + 1], "continuous": cont[i:i + 1]})[0] for i in range(len(same))])
    checks[f"ctc_equal_length_batch_of_{len(same)}_matches_single_rows"] = _cmp(batched, rows)[0]

    # Transformer: right-padded targets score exactly like unpadded ones (causality), and special tokens behave
    e = examples[len(examples) // 2]
    y = list(e.target.tolist())
    short = np.asarray([[BOS_ID] + y], dtype=np.int64)
    padded = np.asarray([[BOS_ID] + y + [PAD_ID, PAD_ID, PAD_ID]], dtype=np.int64)
    f = lambda tin: tf_sess.run(["log_probs"], {"token_ids": e.token_ids[None], "continuous": e.continuous[None], "tgt_in": tin})[0]  # noqa: E731
    checks["transformer_right_padding_does_not_change_earlier_positions"] = _cmp(f(short), f(padded)[:, :short.shape[1]])[0]
    checks["transformer_scores_are_finite_log_probabilities"] = bool(np.isfinite(f(short)).all() and (f(short) <= 1e-6).all())
    lp = f(short)[0]
    checks["transformer_rows_normalise_to_one"] = bool(np.allclose(np.exp(lp).sum(-1), 1.0, atol=1e-4))
    checks["special_token_ids"] = {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID}
    rep["dynamic_and_padding_checks"] = checks
    rep["all_passed"] = bool(rep["bigru_ctc"]["all_close"] and rep["transformer"]["all_close"]
                             and all(v for v in checks.values() if isinstance(v, bool)))
    return rep


# ------------------------------------------------------------------------------------------------ latency
def _stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(ms), "median_ms": round(float(np.median(a)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "mean_ms": round(float(a.mean()), 2), "max_ms": round(float(a.max()), 2)}


def latency_report(model_dir: Path, examples, lm, reranker, ctc_model=None, tf_model=None, repeats: int = 25) -> dict:
    """Load time and per-utterance latency on CPU (ONNX Runtime), at representative lengths; GPU (PyTorch) when available."""
    import onnxruntime as ort
    rep = {"hardware": {"machine": platform.machine(), "platform": platform.platform(), "python": sys.version.split()[0],
                        "onnxruntime": ort.__version__}}
    try:
        import os
        rep["hardware"]["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    loads = []
    for _ in range(3):
        t0 = time.perf_counter()
        backend = sp.OnnxBackend(model_dir)
        loads.append((time.perf_counter() - t0) * 1000)
    rep["model_load_ms"] = {"runs": [round(x, 1) for x in loads], "median": round(float(np.median(loads)), 1)}
    by_len = {}
    for target_len in (20, 50, 100, 200):
        e = min(examples, key=lambda x: abs(x.num_frames - target_len))
        ctc_ms, e2e_ms = [], []
        for i in range(repeats + 3):
            t0 = time.perf_counter()
            backend.ctc_logprobs(e.token_ids, e.continuous)
            t1 = time.perf_counter()
            res = sp.generate(backend, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)
            if reranker is not None:
                sd.pick_by_reranker(res.candidates, res.features, reranker)
            else:
                sd.pick_by_joint_score(res.candidates)
            t2 = time.perf_counter()
            if i >= 3:                                                     # first 3 runs are warm-up
                ctc_ms.append((t1 - t0) * 1000); e2e_ms.append((t2 - t1) * 1000)
        by_len[f"~{target_len} frames (actual {e.num_frames})"] = {"ctc_forward_only": _stats(ctc_ms), "end_to_end_correction": _stats(e2e_ms)}
    rep["cpu_onnxruntime_by_stream_length"] = by_len
    rep["end_to_end_includes"] = "CTC ONNX + prefix beam (width 5) + Transformer greedy + candidate scoring + features + " + \
                                 ("reranker" if reranker is not None else "joint-score pick (no reranker)")
    rep["gpu_pytorch"] = None
    try:
        import torch
        if torch.cuda.is_available() and ctc_model is not None and tf_model is not None:
            dev = torch.device("cuda")
            gb = sp.TorchBackend(ctc_model, tf_model, dev)
            e = min(examples, key=lambda x: abs(x.num_frames - 50))
            ms = []
            for i in range(repeats + 3):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                res = sp.generate(gb, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)
                (sd.pick_by_reranker(res.candidates, res.features, reranker) if reranker is not None else sd.pick_by_joint_score(res.candidates))
                torch.cuda.synchronize()
                if i >= 3:
                    ms.append((time.perf_counter() - t0) * 1000)
            rep["gpu_pytorch"] = {"device": torch.cuda.get_device_name(0), "end_to_end_~50_frames": _stats(ms)}
    except Exception as exc:                                                # GPU timing is optional
        rep["gpu_pytorch"] = f"not measured: {exc}"
    return rep


# ------------------------------------------------------------------------------------------------ orchestration
def export_and_verify(args, ctc_model, tf_model, lm, reranker, test_examples, fixture_examples, vocab) -> dict:
    out = args.model_dir
    ctc_path, tf_path = out / "isha_seq_bigru_ctc.onnx", out / "isha_seq_transformer.onnx"
    export_ctc(ctc_model, ctc_path, args.opset)
    export_transformer(tf_model, tf_path, args.opset)
    report = {"opset_requested": args.opset, "checker": {"bigru_ctc": check_onnx(ctc_path), "transformer": check_onnx(tf_path)}}
    report["parity"] = parity_report(ctc_model, tf_model, ctc_path, tf_path, pick_parity_examples(test_examples, 50))
    report["latency"] = latency_report(out, test_examples, lm, reranker, ctc_model, tf_model)
    if args.onnx_eval:
        backend = sp.OnnxBackend(out)
        systems = {"full_onnx_system": {}}
        for name, exs in (("test", test_examples), ("fixtures", fixture_examples)):
            res = [sp.generate(backend, e.sample_id, e.template_id, e.token_ids, e.continuous, lm, args.beam_width, args.max_decode_len) for e in exs]
            sysmap = sp.systems_from_results(res, reranker)
            systems["full_onnx_system"][name] = sysmap["full_ensemble"] or sysmap["bigru_ctc_plus_transformer"]
        rep = ev.build_report(systems, {"test": test_examples, "fixtures": fixture_examples}, vocab)
        report["onnx_system_evaluation"] = {k: v for k, v in rep["systems"]["full_onnx_system"].items()}
    report["artifacts"] = write_manifest(args, reranker)
    (args.reports_dir / "onnx_export_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if not report["parity"]["all_passed"]:
        raise SystemExit("ONNX parity FAILED; see reports/onnx_export_report.json (artifacts were written but are NOT validated)")
    return report


def write_manifest(args, reranker) -> dict:
    """Artifact sizes + SHA-256, training configuration and environment, for ``models/isha_seq_manifest.json``."""
    names = ["isha_seq_bigru_ctc.onnx", "isha_seq_transformer.onnx", "isha_seq_reranker.json", "isha_seq_reranker.sklearn.joblib",
             "isha_seq_lm.json", "isha_seq_vocab.json"]
    arts = {n: {"bytes": (args.model_dir / n).stat().st_size, "sha256": sha256(args.model_dir / n)} for n in names if (args.model_dir / n).is_file()}
    rt = args.work_dir / "runtime.json"
    manifest = {"schema_version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "artifacts": arts,
                "phase1_onnx_sha256": sha256(args.phase1_onnx) if args.phase1_onnx.is_file() else None,
                "reranker_backend": reranker.backend if reranker is not None else None,
                "training_config": {k: str(v) for k, v in vars(args).items()},
                "runtime": json.loads(rt.read_text()) if rt.is_file() else None,
                "note": "trained on SYNTHETIC data; not evidence of real-world accuracy"}
    (args.model_dir / "isha_seq_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return arts


def package_results(args) -> Path:
    """Zip the produced artifacts, reports, logs and best checkpoints (no caches, no datasets) with a SHA256SUMS file."""
    out = args.work_dir.parent / "isha_phase2b_results.zip"
    picks = []
    for pattern in ("isha_seq_*",):
        picks += [(p, f"models/{p.name}") for p in sorted(args.model_dir.glob(pattern)) if p.is_file()]
    picks += [(p, f"reports/{p.name}") for p in sorted(args.reports_dir.glob("*")) if p.is_file()]
    for n in ("train_log.jsonl", "runtime.json", "environment.json", "smoke_report.json"):
        if (args.work_dir / n).is_file():
            picks.append((args.work_dir / n, f"logs/{n}"))
    for n in ("ctc_best.pt", "transformer_best.pt"):
        if (args.work_dir / "ckpt" / n).is_file():
            picks.append((args.work_dir / "ckpt" / n, f"checkpoints/{n}"))
    sums = "\n".join(f"{sha256(p)}  {arc}" for p, arc in picks) + "\n"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p, arc in picks:
            z.write(p, arc)
        z.writestr("SHA256SUMS.txt", sums)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(picks)} files)")
    return out
