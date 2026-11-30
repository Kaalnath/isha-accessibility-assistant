# Isha Phase 2B: training the sequence-correction ensemble in Google Colab

Turns noisy frame-by-frame predictions into the intended sign sequence while preserving real repetitions
(`please` vs `please → please`, `i need help … i need help`). Three stages:

| Stage | Model | Role |
|---|---|---|
| A | 2-layer BiGRU-CTC (hidden 96/direction, 45 outputs: 44 signs + blank 44) | proposes top-5 candidate sequences (prefix beam search) |
| B | tiny encoder-decoder Transformer (d_model 96, 4 heads, 2+2 layers, 47 tokens: 44 signs + pad 44 / bos 45 / eos 46) | scores every candidate (exact `log P(y\|x)`) and adds a greedy candidate |
| C | bigram/unigram LM (train targets only) + XGBoost reranker (sklearn fallback) | picks the final candidate |

**The data are synthetic.** Every metric measures robustness to the generator's noise model, not real webcam or real-signer accuracy.

## Honest status of this package

* **Executed and verified where it was authored** (NumPy only): dataset regeneration (all 5 SHA-256 hashes match the manifest), strict schema
  validation of 50,010 records, split integrity, ambiguity audit, label alignment (`labels.json` = training bundle = Phase 1 ONNX, 44 classes),
  feature extraction, CTC forward algorithm and prefix beam search (**checked against brute-force path enumeration**), candidate features,
  reranker plumbing (sklearn backend), evaluation harness, batching, the notebook's JSON/cell syntax.
* **Authored but never executed** (PyTorch, `onnx` and XGBoost were not installable there): `seq_models.py`, the training loops, checkpoint/resume,
  ONNX export/parity/latency, the XGBoost backend. `--stage smoke` is their first execution and stops the run if anything is wrong.
* **Not produced yet:** trained weights, `isha_seq_bigru_ctc.onnx`, `isha_seq_transformer.onnx`, `isha_seq_reranker.json`, all trained-system
  metrics, ONNX parity numbers and latency. Nothing in this package fabricates them; an untrained system is reported `NOT TRAINED`.

## Run it in Colab (about 10 minutes of your time; training time is measured, not promised)

1. **Make the project ZIP**: use `isha_phase2b_training_package.zip` as delivered (it contains `app/`, `models/`, `training/`, `tests/`, `data/processed/`
   with the manifest and fixtures, and `docs/`). It does *not* contain the 570 MB dataset: the notebook regenerates it deterministically (about 40 s)
   and **stops if any SHA-256 differs from the manifest**. If you prefer, put your own `isha_seq_train/val/test.jsonl` into `data/processed/` first.
2. Open `training/colab_train_seq_ensemble.ipynb` in Colab (File > Upload notebook).
3. **Runtime > Change runtime type > GPU** (a T4 is fine; CPU also works but is slower).
4. In section 2 choose the source:
   * `SOURCE = "upload"`: run the cell and pick the ZIP in the file dialog; or
   * `SOURCE = "drive"`: copy the unzipped project to Google Drive and set `DRIVE_PROJECT_DIR`.
   Keep `PERSIST_CHECKPOINTS_TO_DRIVE = True` so a disconnect cannot lose progress.
5. Run the cells **in order**:
   1. versions, GPU detection; 2. get the project; 3. install (`training/requirements-colab.txt`, PyTorch is not reinstalled);
   4. **validate** (labels, hashes, strict schema, splits); 5. **smoke test**; 6. train (CTC, then Transformer); 7. LM, reranker, evaluation;
   8. ONNX export, `onnx.checker`, parity, latency; 9. tests + package; then download `isha_phase2b_results.zip`.
6. Set `QUICK = True` in section 6 first if you want a short dry run (3 epochs, 5,000 utterances) before the full run.

### If Colab disconnects
Re-run sections 1-3, then the training cell again. Every stage is resumable (`--resume`): finished stages are skipped and a partial stage continues from
its last checkpoint (`ctc_last.pt` / `transformer_last.pt`, optimizer and scheduler included; per-epoch RNG is seeded with `seed + epoch`).

## The same thing from a terminal

```bash
pip install -r training/requirements-colab.txt            # plus PyTorch from pytorch.org if absent
python training/train_seq_ensemble.py --stage validate --regenerate-data
python training/train_seq_ensemble.py --stage smoke    --regenerate-data   # must pass before anything else
python training/train_seq_ensemble.py --stage all --resume --regenerate-data
python -m pytest tests/test_seq_ensemble.py -q -rs
```
Stages: `validate, smoke, ctc, transformer, lm, rerank, evaluate, export, package` (or `all`). The torch-free stages (`validate`, `lm`) run without PyTorch.

## What you get

```
models/isha_seq_bigru_ctc.onnx   (token_ids[B,T] int64, continuous[B,T,7] f32) -> logits[B,T,45]    dynamic B and T
models/isha_seq_transformer.onnx (token_ids, continuous, tgt_in[B,L]) -> log_probs[B,L,47]          teacher-forcing SCORING graph
models/isha_seq_reranker.json    XGBoost booster (or isha_seq_reranker.sklearn.joblib when the documented fallback was used)
models/isha_seq_lm.json  models/isha_seq_vocab.json  models/isha_seq_manifest.json (sizes, SHA-256, config, runtimes)
reports/phase2b_eval.{json,md}  fixtures_side_by_side.txt  dataset_validation.json  reranker_report.json  onnx_export_report.json  smoke_report.json
```

## Design contracts (do not change one side only)

* **Vocabulary**: `models/labels.json` is canonical (its order is the Phase 1 class-index order; it happens to be alphabetical but is never re-sorted or
  re-derived). Dataset labels are **strings**; they are converted to ids through that mapping and an unknown label rejects the record.
  Input token `44` = `{nothing is predicted}` is input-only: it is never a target. CTC blank = `44`. Transformer: pad `44`, bos `45`, eos `46`.
* **Features** (`app/inference/seq_features.py`, shared by training and inference): `Embedding(45, 32)` + 7 continuous features
  (`confidence, delta_t_prev, delta_t_next, same_as_prev, same_as_next, is_rejected, local_run_length`) = 39 dims. Missing neighbours: timing 0.0, equality 0.0.
  Top-3 alternatives are **preserved in the parsed record but not consumed by any model here**.
* **No leakage**: the model path sees only `token_ids` and `continuous`. Oracle fields (`sign_alignment`, `oracle_frame_alignment`, `noise_events`,
  `diagnostics`, `scenario_type`, `template_id`) live in `Example.meta` and are read only by the evaluator. Ground truth is used in exactly two places:
  the loss targets, and `label_candidates` (0/1 reranker labels assigned after candidates and features exist).
* **Selection discipline**: train = fit; validation = early stopping, and the reranker's training candidates; test and fixtures = read only by `--stage evaluate`.
  Because the neural models were early-stopped on the validation split and the reranker is fitted on it, validation numbers are optimistic for those systems.
  The reranker's honest internal estimate is a grouped (by template) 5-fold run on validation, reported separately.
* **ONNX**: the CTC graph has no packing; production runs one unpadded utterance per call (a batch is exact only for equal-length rows). The Transformer
  graph is causal, so right-padded target rows score exactly like unpadded ones (verified in the parity report).

## Reading the results

* **WER** = (S + D + I) / N_ref pooled over the split; tokens are whole sign labels; S/D/I come from one minimum-edit alignment so the three rates add up.
* **Consecutive-repetition preservation** is paired with **spurious-repeat rate**: a system that always doubles would otherwise look perfect.
* **Ceilings.** Hand-authored fixtures contain 4 `*_merged` repeats that are identical to the `single_*_long_hold` fixtures, so no system exceeds 80% exact on
  the 20 fixtures. On the generated test split, 1 of 5,010 utterances has *every* frame rejected (nothing to recover), 0.06% of utterances share
  their run-length evidence with an utterance that has a different target (0.28% when run lengths are capped at 3), and 117 (2.3%) contain a
  "visually merged" repeat that timing and confidence may only partly resolve. Expect exact-match below 100% by construction.
* All 15 fixture templates also exist as generated templates (11 in train, 2 in validation, 2 in test; no input stream is shared), so fixture
  scores are **not** held-out-sentence evidence. They are regression checks of specific behaviours.

## Troubleshooting

* *regenerated files do NOT match the manifest hashes*: the generator is deterministic for a given Python major version and standard library; use Colab's
  default Python, or upload your original `isha_seq_*.jsonl` files instead.
* *`torch.onnx.export` errors*: the exporter is called with `dynamo=False` (TorchScript path) and opset 17; try `--opset 18`, and read
  `reports/smoke_report.json` (the smoke stage runs the same export on throw-away models).
* *xgboost missing*: the reranker silently uses `HistGradientBoostingClassifier` with the same hyper-parameters and the report states which backend was used.
* *reranker `NOT TRAINED: too few utterances…`*: the guard needs at least 200 validation utterances that have both a correct and an incorrect candidate;
  the reranker is skipped and the system is reported `NOT TRAINED`.
