# Proposed integration plan for the sequence corrector (NOT implemented; do not start before review)

Preconditions (all must hold before any code is wired in):
1. `--stage smoke`, `export` and the full pytest run passed in Colab with real PyTorch/onnx; parity report `all_passed` on at least 50 inputs.
2. The evaluation table shows the full ensemble beating Baseline 1 on the test split **and** on the distinguishable repetition fixtures
   (`*_separated`, `emergency_non_consecutive`, `non_consecutive_please`, single long holds), with a spurious-repeat rate no worse than Baseline 1.
3. Measured CPU median latency per utterance is acceptable for the product (the target is a number to be *measured*, not assumed).
4. A human reviews the fixture side-by-side output.

Design:
* **Where**: after the Phase 1 frame queue. Input is `frame_predictions` (already chronological, one record per frame). Map each record to
  `(token_id, confidence, timestamp)` with `{nothing is predicted}` = 44 for `status != accepted`. `top_3_predictions` stay in the record for a later retrieval layer;
  the current models do not consume them.
* **Module**: move the pure-NumPy decoder (`seq_decode`, `seq_pipeline.OnnxBackend`, feature code already in `app/inference/seq_features.py`) into
  `app/inference/sequence_corrector.py` behind the existing `SequenceCorrector` interface, which already falls back to the rule-based smoother when
  any artifact is missing and refuses to claim neural mode. Load artifacts once at app start; never at request time.
* **Output contract**: add `corrected_sequence` and `correction_mode` (`neural` | `rule_based`) to the analyze response as *additional* fields. Keep `tokens`, `text` and
  `segments` unchanged at first so Phase 1 behaviour and tests stay identical.
* **Speech**: speak only the accepted/corrected sequence, never a raw low-confidence guess. A corrected sequence may contain a sign that was rejected on
  every frame only if the model is explicitly validated for that; default: restrict candidates to signs that appear as a top-1 or top-3 guess somewhere in the input.
* **Rollout**: feature-flagged off by default (`ISHA_SEQ_CORRECTOR=1`), shadow mode first (compute and log, do not display), then display with the raw queue visible.
* **Docker**: add `onnxruntime` (already present) and `xgboost` only if the reranker backend is XGBoost; otherwise the sklearn fallback needs `scikit-learn` + `joblib`.
  Keep model files optional so `docker compose up` works without them.
* **Tests to add at that stage**: end-to-end response contract with and without artifacts, latency budget on the container CPU, rejection-token never spoken.
