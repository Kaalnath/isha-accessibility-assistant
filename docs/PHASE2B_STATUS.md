# Phase 2B status: sequence-correction ensemble

**Bottom line: the training pipeline is built and its torch-free half is verified; no model has been trained, exported or evaluated.**
PyTorch, `onnx`, `onnxscript` and `xgboost` were not installable in the authoring environment (no network), so every trained-system number,
every ONNX artifact and every latency figure is still outstanding. Nothing below fabricates them.

## Verified by execution (NumPy-only code, real data)

| Item | Result |
|---|---|
| Label alignment | `models/labels.json` = training bundle `class_labels.json` (all 44, index by index) = provisional label file; Phase 1 ONNX has 44 output classes. Phase 1 ONNX SHA-256 `00b5b02d…550ec39` unchanged. The canonical order happens to be alphabetical; it is never re-sorted. |
| Dataset | Regenerated all 50,010 records deterministically; **5/5 SHA-256 match the supplied manifest** (also exercised through `ensure_dataset`, the path Colab uses). |
| Strict schema | 0 of 50,010 records rejected (39,980 train / 5,010 val / 5,010 test / 20 fixtures). *Correction during this work:* my first validator wrongly rejected 2.8% of records because a rejected frame may legitimately have `top3_predictions[i] = null`; the rule is now "null only on a rejected frame". |
| Split integrity | 0 shared sample ids, template ids or identical input streams between train/val/test. All 15 fixture templates also exist as generated templates (11 train, 2 val, 2 test), with no shared input stream. |
| Ambiguity | Exact identical-input conflicts only in the fixtures (4 groups, exact-match ceiling 80%). Generated test split: 0.06% of utterances share run-length evidence with a different target (0.28% with runs capped at 3); 117 (2.3%) contain a visually merged repeat; 1 of 5,010 has every frame rejected (unrecoverable). |
| CTC | Forward algorithm vs brute-force enumeration of every alignment: 1,447 targets, max error 7e-15 (unreachable targets give `-inf`). Prefix beam search vs brute force: 7,441 sequences, max error 7e-15. `[a,a,blank,a]` → `a a`; a long hold of `a` → one `a`. |
| Candidate scoring | Right-padded batch scoring equals single scoring (max diff 4e-15, including an empty candidate). |
| LM | Refit on train targets reproduces `models/isha_seq_lm.json` byte for byte. |
| Baseline 1 (rule dedup) | Test WER 57.5%, exact 12.75%; fixtures WER 31.11%, exact 40.0%. Reproduced by two independent evaluator implementations. |
| Tests | see the final report: `tests/test_seq_ensemble.py` 62 passed / 0 failed / 7 skipped with the full dataset and slow tests enabled. |

## Authored, statically checked, NOT executed

`training/seq_models.py`, the loops in `train_seq_ensemble.py` (CTC/Transformer training, checkpoint + resume, curriculum, early stopping),
`seq_export.py` (ONNX export, checker, parity, latency), `seq_smoke.py`, and the XGBoost backend. Static evidence only: all modules compile, a
`symtable` scan finds no undefined names, and a stub-torch run (`scripts/static_check_torch_stub.py`) drives every constructor and `forward`. That stub
checks typos and plumbing, not tensor math, shapes, gradients or ONNX export.

## Outstanding (must be run in Colab)

1. `--stage smoke`: first execution of the torch code, with independent references (CTC loss vs NumPy, padding/causality, overfit, ONNX round trip).
2. Train Stage A and B; fit the reranker; evaluate on test and fixtures; export; parity on 50 held-out inputs; latency.
3. Review the numbers, **then** the separate integration stage (`PHASE2B_INTEGRATION_PLAN.md`).

## Not done on purpose

The live Flask endpoint is not wired to any Phase 2 code (a test asserts `sign.py` / `pipeline.py` do not reference it), the Phase 1 model, labels,
preprocessing and 0.60 threshold are untouched, and low-confidence guesses are never spoken.
