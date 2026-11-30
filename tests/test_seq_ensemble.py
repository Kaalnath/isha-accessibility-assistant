"""Phase 2B tests: vocabulary, dataset schema, features, CTC / Transformer decoding contracts, evaluation, leakage guards,
reranker plumbing, graceful fallback, and (when the dependencies / trained artifacts exist) torch checkpoints, ONNX parity and the
trained ensemble's repetition behaviour and latency.

What runs where
  * always (NumPy only): everything except the groups below. CTC routines are checked against brute-force path enumeration.
  * needs the FULL dataset ($ISHA_SEQ_DATA_DIR, regenerate with training/generate_seq_dataset.py): split integrity on real data.
  * needs PyTorch (+ onnx): checkpoint round trip, ONNX export / checker / parity. SKIPPED here when they are not installed.
  * needs TRAINED artifacts in models/: repetition preservation and latency of the real ensemble. SKIPPED until they exist.
Plumbing tests that use a fake backend say so in their names; they prove nothing about trained-model quality.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from helpers import BUNDLE_DIR, MODEL_DIR, ROOT, skip

sys.path.insert(0, str(ROOT / "training"))
from app.inference import seq_features as sf
from app.inference.seq_lm import BigramLM
from app.inference.sequence_corrector import (REJECT_TOKEN, REQUIRED_NEURAL_FILES, SequenceCorrector,
                                              rule_based_correct)
import seq_eval
import seq_batching
import seq_data
import seq_decode as sd
import seq_evaluate as sev
import seq_pipeline as sp

DATA_DIR = Path(os.environ.get("ISHA_SEQ_DATA_DIR", ROOT / "data" / "processed"))


def raises(exc, fn):
    try:
        fn()
    except exc as e:
        return e
    raise AssertionError(f"expected {exc.__name__}")


def vocab():
    return sf.load_vocabulary(MODEL_DIR / "labels.json")


def fixtures():
    p = DATA_DIR / "isha_seq_fixtures.jsonl"
    if not p.is_file():
        skip("fixtures not available")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


# ---------------- vocabulary ----------------
def test_vocabulary_matches_the_phase1_label_order_and_is_not_resorted():
    v = vocab()
    runtime = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["labels"]
    assert v.labels == runtime and len(v.labels) == 44
    if (BUNDLE_DIR / "class_labels.json").is_file():
        mapping = json.loads((BUNDLE_DIR / "class_labels.json").read_text(encoding="utf-8"))
        assert all(v.label_to_id[n] == i for n, i in mapping.items())
    assert (sf.REJECT_ID, sf.CTC_BLANK_ID, sf.PAD_ID, sf.BOS_ID, sf.EOS_ID) == (44, 44, 44, 45, 46)
    assert sf.INPUT_VOCAB_SIZE == 45 and sf.CTC_OUTPUT_SIZE == 45 and sf.TRANSFORMER_VOCAB_SIZE == 47


def test_encode_tokens_and_targets():
    v = vocab()
    assert v.encode_tokens([REJECT_TOKEN, None, "again", "write"]) == [44, 44, 0, 43]
    assert v.encode_clean(["good morning", "write"]) == [12, 43]
    raises(ValueError, lambda: v.encode_tokens(["not a sign"]))
    raises(ValueError, lambda: v.encode_clean([REJECT_TOKEN]))          # 44 is input-only, never a target
    raises(ValueError, lambda: sf.Vocabulary(["a", "a"] + [str(i) for i in range(42)]))
    raises(ValueError, lambda: sf.Vocabulary(["a"]))


def test_shipped_vocab_contract_is_reproducible():
    shipped = json.loads((MODEL_DIR / "isha_seq_vocab.json").read_text(encoding="utf-8"))
    assert shipped == sf.vocabulary_contract(vocab())


# ---------------- per-frame features ----------------
def test_frame_features_values_shape_and_order():
    ids, c = sf.frame_features([44, 14, 14, 14, 44, 20], [.1, .9, .8, .7, .2, .95], [0, .1, .2, .3, .4, 3.0])
    assert ids.dtype == np.int64 and c.dtype == np.float32 and c.shape == (6, 7) and len(sf.FEATURE_NAMES) == 7
    assert np.allclose(c[:, 0], [.1, .9, .8, .7, .2, .95])                              # confidence
    assert np.allclose(c[:, 1], [0, .1, .1, .1, .1, 2.0])                               # delta_t_prev, 3.0 s gap clipped to 2.0
    assert np.allclose(c[:, 2], [.1, .1, .1, .1, 2.0, 0])                               # delta_t_next
    assert c[:, 3].tolist() == [0, 0, 1, 1, 0, 0] and c[:, 4].tolist() == [0, 1, 1, 0, 0, 0]
    assert c[:, 5].tolist() == [1, 0, 0, 0, 1, 0]                                       # is_rejected
    assert np.allclose(c[:, 6], [1 / 20, 3 / 20, 3 / 20, 3 / 20, 1 / 20, 1 / 20])       # run length / cap


def test_run_length_is_capped_and_single_frame_works():
    _, c = sf.frame_features([3] * 50, [.5] * 50, np.arange(50) * 0.1)
    assert np.all(c[:, 6] == 1.0)
    ids, c1 = sf.frame_features([7], [0.5], [0.0])
    assert c1.shape == (1, 7) and c1[0, 1] == 0 and c1[0, 2] == 0 and c1[0, 3] == 0 and c1[0, 4] == 0


def test_frame_features_reject_invalid_input():
    ok = ([1, 2], [.5, .5], [0.0, 0.1])
    raises(ValueError, lambda: sf.frame_features([], [], []))
    raises(ValueError, lambda: sf.frame_features([1, 2], [.5], [0.0, 0.1]))
    raises(ValueError, lambda: sf.frame_features([1, 45], [.5, .5], [0.0, 0.1]))        # id outside 0..44
    raises(ValueError, lambda: sf.frame_features([1, 2], [.5, 1.5], [0.0, 0.1]))
    raises(ValueError, lambda: sf.frame_features([1, 2], [.5, float("nan")], [0.0, 0.1]))
    raises(ValueError, lambda: sf.frame_features([1, 2], [.5, .5], [0.2, 0.1]))         # decreasing timestamps
    sf.frame_features(*ok)


def test_example_to_arrays_uses_only_non_oracle_fields():
    v = vocab()
    ex = {"raw_tokens": ["home", REJECT_TOKEN], "confidence_scores": [.9, .1], "timestamps_seconds": [0, .1],
          "clean_sequence": ["home"]}                                                    # no diagnostics/noise_events keys at all
    a = sf.example_to_arrays(ex, v)
    assert a["token_ids"].tolist() == [14, 44] and a["target"].tolist() == [14]


# ---------------- dataset contract ----------------
def test_fixtures_satisfy_the_feature_and_target_contract():
    v = vocab()
    for ex in fixtures():
        a = sf.example_to_arrays(ex, v)
        assert a["target"].max() <= 43 and len(a["target"]) >= 1
        assert [f["prediction"] for f in ex["raw_frame_stream"]] == ex["raw_tokens"]
        assert len(ex["raw_tokens"]) == len(ex["timestamps_seconds"]) == len(ex["confidence_scores"]) == len(ex["top3_predictions"])


def test_merged_repeat_fixtures_are_indistinguishable_from_long_holds_so_no_system_can_pass_both():
    fx = {e["scenario_type"]: e for e in fixtures()}
    for w in ("please", "again", "i_need_help", "understand"):
        merged, hold, sep = fx[f"fixture/repeat_{w}_merged"], fx[f"fixture/single_{w}_long_hold"], fx[f"fixture/repeat_{w}_separated"]
        same = lambda a, b: all(a[k] == b[k] for k in ("raw_tokens", "timestamps_seconds", "confidence_scores"))
        assert same(merged, hold) and merged["clean_sequence"] != hold["clean_sequence"]      # contradictory inputs
        assert not same(sep, hold)                                                            # separated repeats are learnable


# ---------------- evaluation harness correctness ----------------
def test_edit_ops_counts_substitutions_deletions_insertions():
    assert seq_eval.edit_ops([1, 2, 3], [1, 2, 3]) == (0, 0, 0)
    assert seq_eval.edit_ops([1, 2, 3], [1, 3]) == (0, 1, 0)
    assert seq_eval.edit_ops([1, 2], [1, 2, 3]) == (0, 0, 1)
    assert seq_eval.edit_ops([1, 2, 3], [1, 9, 3]) == (1, 0, 0)
    assert seq_eval.edit_ops([], [4, 5]) == (0, 0, 2) and seq_eval.edit_ops([4, 5], []) == (0, 2, 0)
    S, D, I = seq_eval.edit_ops([1, 2, 3, 4], [2, 9, 4, 5])
    assert S + D + I == 3                                                                  # minimal distance (Levenshtein)


def test_evaluate_reports_wer_parts_that_add_up():
    v = vocab()
    exs = [{"clean_sequence": ["again", "agree"], "raw_tokens": [], "scenario_type": "short", "noise_events": [], "diagnostics": {}},
           {"clean_sequence": ["again"], "raw_tokens": [], "scenario_type": "short", "noise_events": [], "diagnostics": {}}]
    outputs = iter([[0, 2, 1], [0]])                                   # ex1: 1 insertion ("answer"), ex2: exact
    rep = seq_eval.evaluate(lambda e: next(outputs), exs, v)["overall"]
    assert rep["ref_words"] == 3 and rep["ins_rate_pct"] == round(100 / 3, 2) and rep["wer_pct"] == round(100 / 3, 2)
    assert rep["exact_match_pct"] == 50.0 and rep["sub_rate_pct"] == 0 and rep["del_rate_pct"] == 0


def test_baseline_fixture_regression_numbers():
    v = vocab()
    rep = seq_eval.evaluate(seq_eval.baseline_system(v), fixtures(), v)
    assert rep["overall"]["exact_match_pct"] == 40.0 and rep["overall"]["n"] == 20
    assert rep["edge_cases"]["nothing_token_leak_rate_pct"] == 0.0


# ---------------- Baseline 1 / rule-based fallback behaviour ----------------
def test_rule_based_removes_every_nothing_token_and_none():
    out = rule_based_correct([REJECT_TOKEN, "wait", None, REJECT_TOKEN, "stop", REJECT_TOKEN])
    assert out == ["wait", "stop"] and REJECT_TOKEN not in out


def test_rule_based_collapses_consecutive_repeats_known_limitation():
    """By design Baseline 1 cannot tell `please please` from a long hold: both become one `please`."""
    assert rule_based_correct(["please", "please", "please"]) == ["please"]
    assert rule_based_correct(["please", REJECT_TOKEN, "please"]) == ["please"]            # still collapses after dropping the gap


def test_rule_based_keeps_non_consecutive_repeats():
    assert rule_based_correct(["wait", "stop", "wait"]) == ["wait", "stop", "wait"]
    assert rule_based_correct(["i need help", "sick", "i need help"]) == ["i need help", "sick", "i need help"]


def test_rule_based_on_empty_and_all_rejected_input():
    assert rule_based_correct([]) == [] and rule_based_correct([REJECT_TOKEN, None]) == []


# ---------------- corrector: graceful fallback ----------------
def test_corrector_falls_back_when_model_dir_is_missing_or_wrong(tmp_path):
    for d in (None, tmp_path / "does_not_exist", tmp_path):
        c = SequenceCorrector(d)
        r = c.correct(["a", "a", REJECT_TOKEN, "b"])
        assert r.tokens == ["a", "b"] and r.mode == "rule_based" and r.fallback_reason == "phase2_models_missing"
        assert not c.status.neural_available
    assert set(REQUIRED_NEURAL_FILES) <= set(SequenceCorrector(tmp_path).status.missing_files)


def test_corrector_with_only_phase1_models_dir_still_works():
    c = SequenceCorrector(MODEL_DIR)                                   # real models dir: has isha_sign.onnx, no BiGRU
    assert c.status.mode == "rule_based" and "isha_seq_bigru_ctc.onnx" in c.status.missing_files


def test_corrector_never_claims_neural_mode_even_if_files_exist(tmp_path):
    for f in (*REQUIRED_NEURAL_FILES, "isha_seq_transformer.onnx"):
        (tmp_path / f).write_bytes(b"x")
    c = SequenceCorrector(tmp_path)
    assert c.status.mode == "rule_based" and c.status.reason == "neural_decoder_not_implemented" and not c.status.neural_available
    assert c.correct(["a"]).mode == "rule_based"


def test_corrector_construction_never_raises_and_validates_call_inputs(tmp_path):
    f = tmp_path / "a_file"; f.write_text("x")
    for d in (f, "relative/nowhere", 123):
        SequenceCorrector(d)                                           # must not raise
    c = SequenceCorrector(None)
    raises(ValueError, lambda: c.correct(["a", "b"], timestamps=[0.0]))
    assert c.correct([], timestamps=[], confidences=[]).tokens == []


# ---------------- latency (rule-based path and feature extraction only) ----------------
def test_latency_rule_based_and_features_for_the_longest_dataset_stream_under_50ms():
    T = 222                                                            # longest stream in the dataset
    toks = (["home", REJECT_TOKEN, "meet"] * T)[:T]
    t0 = time.perf_counter()
    for _ in range(50):
        SequenceCorrector(None).correct(toks)
    rule_ms = (time.perf_counter() - t0) / 50 * 1000
    ids = [44, 14, 20] * 74
    t0 = time.perf_counter()
    for _ in range(50):
        sf.frame_features(ids[:T], [.5] * T, np.arange(T) * 0.1)
    feat_ms = (time.perf_counter() - t0) / 50 * 1000
    assert rule_ms < 50 and feat_ms < 50, (rule_ms, feat_ms)


# ---------------- language model ----------------
def test_lm_conditional_probabilities_sum_to_one_and_json_roundtrips(tmp_path):
    lm = BigramLM.fit([[0, 1, 2], [0, 1], [3]], lam=0.7, k=0.1)
    for prev in (-1, 0, 1, 2, 3, 40):
        assert abs(sum(lm._p(prev, w) for w in list(range(44)) + [-2]) - 1.0) < 1e-9
    lm.save(tmp_path / "lm.json")
    again = BigramLM.load(tmp_path / "lm.json")
    assert abs(again.logprob([0, 1, 2]) - lm.logprob([0, 1, 2])) < 1e-12
    assert lm.logprob([0, 1]) > lm.logprob([2, 3])                     # seen order beats unseen order


def test_shipped_lm_was_fit_on_train_only_and_reproduces_from_the_train_file():
    train = DATA_DIR / "isha_seq_train.jsonl"
    if not train.is_file():
        skip("full train split not present; run with ISHA_SEQ_DATA_DIR pointing at the regenerated dataset")
    v = vocab()
    shipped = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    seqs = [v.encode_clean(json.loads(l)["clean_sequence"]) for l in train.read_text(encoding="utf-8").splitlines()]
    refit = BigramLM.fit(seqs, lam=shipped.lam, k=shipped.k)
    assert refit.to_json() == shipped.to_json()                        # counts come from train and nothing else


# ---------------- required by the task but NOT possible yet: explicit skips ----------------


# =====================================================================================================================
# helpers for the Phase 2B pipeline tests
# =====================================================================================================================
import itertools
import unittest
from importlib.util import find_spec

BLANK = sf.CTC_BLANK_ID
HAS_TORCH = find_spec("torch") is not None
HAS_ONNX = find_spec("onnx") is not None and find_spec("onnxruntime") is not None
TRAINED_FILES = ("isha_seq_bigru_ctc.onnx", "isha_seq_transformer.onnx", "isha_seq_lm.json")
HAS_TRAINED = all((MODEL_DIR / n).is_file() for n in TRAINED_FILES)


def fixture_examples():
    p = DATA_DIR / "isha_seq_fixtures.jsonl"
    if not p.is_file():
        skip("fixtures not available")
    ls = seq_data.load_split(p, vocab(), "fixtures")
    assert not ls.rejected, ls.rejected
    return {e.meta["scenario_type"].split("/", 1)[1]: e for e in ls.examples}


def raw_record(**over):
    """A minimal valid dataset record (strings, as the generator writes them) with optional overrides."""
    toks = ["please", "please", REJECT_TOKEN, "again"]
    rec = {"sample_id": "t1", "split": "validation", "schema_version": "isha_seq_v1", "template_id": "T1",
           "scenario_type": "short", "clean_sequence": ["please", "again"], "raw_tokens": toks,
           "timestamps_seconds": [0.0, 0.1, 0.2, 0.3], "confidence_scores": [0.9, 0.8, 0.3, 0.7],
           "raw_frame_stream": [{"timestamp": t, "prediction": k, "confidence": c, "accepted": k != REJECT_TOKEN}
                                for t, k, c in zip([0.0, 0.1, 0.2, 0.3], toks, [0.9, 0.8, 0.3, 0.7])],
           "top3_predictions": [[["please", 0.9]], [["please", 0.8]], None, [["again", 0.7]]],
           "noise_events": [], "diagnostics": {}}
    rec.update(over)
    if "raw_frame_stream" not in over:                                   # keep the stream consistent with any overridden flat arrays
        rec["raw_frame_stream"] = [{"timestamp": t, "prediction": k, "confidence": c, "accepted": k != REJECT_TOKEN}
                                   for t, k, c in zip(rec["timestamps_seconds"], rec["raw_tokens"], rec["confidence_scores"])]
    return rec


def parse(rec, split="validation"):
    return seq_data.parse_record(rec, vocab(), split)


def one_hot_logp(path, C=45, sharp=12.0):
    x = np.full((len(path), C), -sharp)
    x[np.arange(len(path)), path] = sharp
    return sd.log_softmax(x)


class FakeBackend(sp.Backend):
    """NOT a model. CTC: mass on each frame's token (by confidence), else blank. Transformer: a causal bigram stand-in."""
    def __init__(self, lm):
        self.lm = lm

    def ctc_logprobs(self, ids, cont):
        p = np.full((len(ids), 45), 1e-4)
        for t, i in enumerate(ids):
            if i == 44:
                p[t, 44] = 0.9
            else:
                p[t, i] = 0.2 + 0.7 * cont[t, 0]
                p[t, 44] = 1 - p[t, i]
        return sd.log_softmax(np.log(p / p.sum(1, keepdims=True)))

    def tf_logprobs(self, ids, cont, tin):
        B, L = tin.shape
        out = np.full((B, L, 47), np.log(1e-6))
        for b in range(B):
            for t in range(L):
                if tin[b, t] == sf.PAD_ID:
                    continue
                prev = -1 if tin[b, t] == sf.BOS_ID else int(tin[b, t])
                row = np.full(47, 1e-6)
                for w in range(44):
                    row[w] = self.lm._p(prev, w)
                row[sf.EOS_ID] = self.lm._p(prev, -2)
                out[b, t] = np.log(row / row.sum())
        return out


# =====================================================================================================================
# 1. canonical vocabulary alignment
# =====================================================================================================================
def test_vocabulary_check_against_labels_bundle_and_phase1_onnx():
    onnx = MODEL_DIR / "isha_sign.onnx"
    res = seq_data.verify_vocabulary(MODEL_DIR / "labels.json", onnx if onnx.is_file() else None,
                                     BUNDLE_DIR / "class_labels.json", None)
    assert res["n_labels"] == 44 and res["bundle_class_labels"] == "identical index-by-index"
    if onnx.is_file():
        assert res["phase1_onnx"]["output_classes"] == 44


def test_vocabulary_check_rejects_a_misordered_or_wrong_sized_label_file(tmp_path):
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    assert labels["labels"] == sorted(labels["labels"])                                   # canonical order happens to be alphabetical...
    swapped = list(labels["labels"]); swapped[0], swapped[1] = swapped[1], swapped[0]      # ...so mis-order it with a real permutation
    (tmp_path / "labels.json").write_text(json.dumps(dict(labels, labels=swapped)))
    assert BUNDLE_DIR.joinpath("class_labels.json").is_file()
    assert raises(RuntimeError, lambda: seq_data.verify_vocabulary(tmp_path / "labels.json", None, BUNDLE_DIR / "class_labels.json"))
    short = dict(labels, labels=labels["labels"][:43])
    (tmp_path / "short.json").write_text(json.dumps(short))
    assert raises(Exception, lambda: sf.load_vocabulary(tmp_path / "short.json"))


def test_vocab_artifact_has_explicit_mapping_consistent_with_labels_json():
    art = json.loads((MODEL_DIR / "isha_seq_vocab.json").read_text(encoding="utf-8"))
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["labels"]
    assert art["labels"] == labels and all(labels[i] == n for n, i in art["label_to_id"].items()) and len(art["label_to_id"]) == 44
    assert art["transformer_output"] == {"size": 47, "pad_id": 44, "bos_id": 45, "eos_id": 46}
    assert art["ctc_output"] == {"size": 45, "blank_id": 44} and art["input_vocabulary"]["reject_id"] == 44


# =====================================================================================================================
# 2. dataset schema validation (strict, nothing silently repaired)
# =====================================================================================================================
def test_valid_record_parses_with_string_labels_converted_through_the_canonical_mapping():
    e = parse(raw_record())
    v = vocab()
    assert e.token_ids.tolist() == [v.label_to_id["please"], v.label_to_id["please"], 44, v.label_to_id["again"]]
    assert e.target.tolist() == [v.label_to_id["please"], v.label_to_id["again"]] and e.continuous.shape == (4, 7)
    assert e.top3_ids[2].tolist() == [-1, -1, -1]                          # null top-3 on a rejected frame is preserved as "missing"


def test_malformed_records_are_rejected_with_a_reason_and_never_repaired():
    bad = {
        "unknown input label": raw_record(raw_tokens=["please", "pleez", REJECT_TOKEN, "again"]),
        "unknown target label": raw_record(clean_sequence=["please", "nonsense"]),
        "rejection token in target": raw_record(clean_sequence=["please", REJECT_TOKEN]),
        "empty target": raw_record(clean_sequence=[]),
        "length mismatch": raw_record(confidence_scores=[0.9, 0.8, 0.3]),
        "confidence > 1": raw_record(confidence_scores=[0.9, 1.4, 0.3, 0.7]),
        "timestamps going backwards": raw_record(timestamps_seconds=[0.0, 0.3, 0.2, 0.4]),
        "wrong schema": raw_record(schema_version="isha_seq_v0"),
        "wrong split": raw_record(split="train"),
        "missing field": {k: v for k, v in raw_record().items() if k != "top3_predictions"},
        "null top3 on an ACCEPTED frame": raw_record(top3_predictions=[None, [["please", 0.8]], None, [["again", 0.7]]]),
        "top3 unknown label": raw_record(top3_predictions=[[["zzz", 0.9]], [["please", 0.8]], None, [["again", 0.7]]]),
    }
    for why, rec in bad.items():
        err = raises(seq_data.RecordError, lambda r=rec: parse(r))
        assert str(err), why
    # stream / flat-array disagreement is caught too
    rec = raw_record()
    rec["raw_frame_stream"][1]["prediction"] = "again"
    assert raises(seq_data.RecordError, lambda: parse(rec))


def test_load_split_reports_rejected_ids_and_reasons(tmp_path):
    good = raw_record(sample_id="ok1")
    bad = raw_record(sample_id="bad1", clean_sequence=["please", "nonsense"])
    dup = raw_record(sample_id="ok1")
    f = tmp_path / "isha_seq_val.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in (good, bad, dup)) + "\nnot json\n")
    ls = seq_data.load_split(f, vocab(), "validation")
    ids = {r["sample_id"]: r["reason"] for r in ls.rejected}
    assert "bad1" in ids and "unknown target label" in ids["bad1"]
    assert "ok1" in ids and "duplicate" in ids["ok1"]                     # a duplicated id drops both copies
    assert any(r["sample_id"] is None for r in ls.rejected)               # the non-JSON line is reported, with its line number
    assert len(ls.examples) == 0 and ls.lines == 4


def test_shipped_fixtures_all_pass_the_strict_parser():
    assert len(fixture_examples()) == 20


# =====================================================================================================================
# 3. feature extraction is shared and never uses top-3 / oracle metadata
# =====================================================================================================================
def test_top3_and_oracle_fields_do_not_change_the_model_inputs():
    a = parse(raw_record())
    rec = raw_record(top3_predictions=[[["home", 0.5]], [["wait", 0.4]], None, [["write", 0.1]]],
                     noise_events=[{"type": "pause"}], diagnostics={"x": 1}, scenario_type="long")
    rec["sign_alignment"] = [{"label": "zzz"}]
    b = parse(rec)
    assert np.array_equal(a.token_ids, b.token_ids) and np.array_equal(a.continuous, b.continuous)
    assert not np.array_equal(a.top3_ids, b.top3_ids)                      # top-3 IS preserved in the example, just never fed to models
    assert a.meta != b.meta                                                # oracle info lives only in ``meta``


def test_continuous_features_match_the_shared_contract_exactly():
    e = parse(raw_record())
    ids, cont = sf.frame_features(e.token_ids.tolist(), [0.9, 0.8, 0.3, 0.7], [0.0, 0.1, 0.2, 0.3])
    assert np.array_equal(cont, e.continuous) and e.continuous.dtype == np.float32
    assert e.continuous.shape[1] == sf.NUM_CONTINUOUS == 7 and len(sf.FEATURE_NAMES) == 7
    assert e.continuous[0, sf.FEATURE_NAMES.index("delta_t_prev")] == 0.0   # first frame: no previous neighbour -> 0
    assert e.continuous[-1, sf.FEATURE_NAMES.index("delta_t_next")] == 0.0  # last frame: no next neighbour -> 0
    assert e.continuous[2, sf.FEATURE_NAMES.index("is_rejected")] == 1.0


# =====================================================================================================================
# 4. CTC blank-token behaviour (checked against brute force)
# =====================================================================================================================
def brute_force(logp, blank):
    T, C = logp.shape
    acc = {}
    for path in itertools.product(range(C), repeat=T):
        lp = sum(logp[t, q] for t, q in enumerate(path))
        seq = tuple(sd.ctc_collapse(path, blank))
        acc[seq] = np.logaddexp(acc[seq], lp) if seq in acc else lp
    return acc


def test_ctc_collapse_merges_repeats_then_drops_blanks():
    assert sd.ctc_collapse([0, 0, BLANK, 0], BLANK) == [0, 0]
    assert sd.ctc_collapse([0, 0, 0], BLANK) == [0]
    assert sd.ctc_collapse([BLANK, BLANK], BLANK) == []
    assert sd.ctc_collapse([1, BLANK, 1, BLANK, 2], BLANK) == [1, 1, 2]


def test_ctc_forward_algorithm_matches_brute_force_for_every_target_including_unreachable_ones():
    for seed in range(8):
        rng = np.random.default_rng(seed)
        C, T = 4, int(rng.integers(3, 6))
        logp = sd.log_softmax(rng.normal(size=(T, C)) * 2)
        bf = brute_force(logp, C - 1)
        for L in range(0, 4):
            for tgt in itertools.product(range(C - 1), repeat=L):
                got = sd.ctc_sequence_logprob(logp, tgt, C - 1)
                if tgt in bf:
                    assert abs(got - bf[tgt]) < 1e-9
                else:
                    assert got == -np.inf


def test_ctc_prefix_beam_search_matches_brute_force_ranking_when_unpruned_and_wide():
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        C, T = 4, int(rng.integers(3, 6))
        logp = sd.log_softmax(rng.normal(size=(T, C)) * 2)
        bf = brute_force(logp, C - 1)
        res = sd.ctc_prefix_beam_search(logp, beam_width=10_000, blank=C - 1, top_n=len(bf), prune_logp=-np.inf)
        assert res[0][0] == max(bf, key=bf.get)
        assert all(abs(lp - bf[seq]) < 1e-9 for seq, lp in res)


def test_ctc_blank_is_class_44_and_never_appears_in_a_decoded_sequence():
    a, b = 3, 7
    lp = one_hot_logp([a, a, BLANK, BLANK, b, BLANK, a])
    assert sd.ctc_greedy(lp) == [a, b, a]
    assert all(BLANK not in seq for seq, _ in sd.ctc_prefix_beam_search(lp, 5))
    assert sd.ctc_prefix_beam_search(lp, 5)[0][0] == (a, b, a)


def test_ctc_keeps_a_repeated_sign_only_when_a_blank_separates_it_and_a_long_hold_is_one_sign():
    p = 5
    assert sd.ctc_prefix_beam_search(one_hot_logp([p, p, BLANK, p, p, p]), 5)[0][0] == (p, p)
    assert sd.ctc_prefix_beam_search(one_hot_logp([p] * 6), 5)[0][0] == (p,)
    # a target that needs more frames than exist (p, p needs >= 3 frames) cannot be aligned
    assert sd.ctc_sequence_logprob(one_hot_logp([p, p]), [p, p], BLANK) == -np.inf


# =====================================================================================================================
# 5. Transformer special tokens, 6. padding and sequence lengths
# =====================================================================================================================
def test_transformer_special_token_layout_and_scoring_ignore_pad():
    tin, tout = sd.pad_targets([[3, 4], [], [9]])
    assert tin.tolist() == [[45, 3, 4], [45, 44, 44], [45, 9, 44]]
    assert tout.tolist() == [[3, 4, 46], [46, 44, 44], [9, 46, 44]]
    lp = np.log(np.full((3, 3, 47), 1 / 47))
    s = sd.sequence_logprobs_from_logprobs(lp, tout)
    assert np.allclose(s, [3 * np.log(1 / 47), 1 * np.log(1 / 47), 2 * np.log(1 / 47)])      # pad positions contribute 0


def test_greedy_choice_never_emits_pad_or_bos_and_stops_at_eos():
    v = np.full(47, -5.0)
    v[sf.PAD_ID], v[sf.BOS_ID] = 0.0, -0.1                                  # the two highest values are forbidden outputs
    v[7] = -1.0
    assert sd.greedy_step_choice(v) == 7
    calls = []

    def step(tgt):
        calls.append(list(tgt))
        row = np.full((len(tgt), 47), -9.0)
        row[-1, [1, 2, sf.EOS_ID][min(len(tgt) - 1, 2)]] = 0.0
        return row
    assert sd.transformer_greedy_decode(step, 10) == [1, 2] and calls[0] == [sf.BOS_ID]   # starts from BOS, never sees a target


def test_collate_padding_lengths_masks_and_special_tokens():
    exs = list(fixture_examples().values())[:6]
    b = seq_batching.collate(exs)
    T = max(e.num_frames for e in exs)
    assert b["token_ids"].shape == (6, T) and b["continuous"].shape == (6, T, 7)
    for i, e in enumerate(exs):
        n, L = e.num_frames, len(e.target)
        assert b["lengths"][i] == n and b["src_pad_mask"][i].sum() == T - n
        assert (b["token_ids"][i, n:] == 44).all() and (b["continuous"][i, n:] == 0).all()
        assert np.array_equal(b["token_ids"][i, :n], e.token_ids)
        assert b["tgt_in"][i, 0] == sf.BOS_ID and b["tgt_out"][i, L] == sf.EOS_ID and b["target_lengths"][i] == L
        assert (b["tgt_out"][i, L + 1:] == sf.PAD_ID).all() and (b["tgt_in"][i, L + 1:] == sf.PAD_ID).all()
        assert b["targets"][i, :L].tolist() == e.target.tolist() and b["targets"].max() <= 43


def test_length_bucketing_covers_every_index_once_and_cuts_padding():
    rng = np.random.default_rng(0)
    lens = rng.integers(1, 200, size=2000)
    batches = seq_batching.length_bucketed_batches(lens, range(2000), 32, np.random.default_rng(1))
    assert sorted(i for b in batches for i in b) == list(range(2000))
    waste = lambda bs: 1 - sum(lens[i] for b in bs for i in b) / sum(len(b) * max(lens[i] for i in b) for b in bs)   # noqa: E731
    plain = [list(range(s, min(s + 32, 2000))) for s in range(0, 2000, 32)]
    assert waste(batches) < 0.5 * waste(plain)


def test_curriculum_starts_with_short_streams_and_ends_with_everything():
    lens = np.random.default_rng(0).integers(1, 200, size=1000)
    sizes = [len(seq_batching.curriculum_indices(lens, e, 3)) for e in range(5)]
    assert sizes == sorted(sizes) and sizes[0] == 400 and sizes[3] == sizes[4] == 1000
    first = seq_batching.curriculum_indices(lens, 0, 3)
    assert lens[first].max() <= np.sort(lens)[399]                         # the epoch-0 subset really is the shortest 40%


def test_scoring_a_candidate_in_a_padded_batch_equals_scoring_it_alone():
    lm = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    be = FakeBackend(lm)
    e = fixture_examples()["transition_noise"]
    cands = [[1, 2, 3], [], [4], [1, 2, 3, 4, 5]]
    tin, tout = sd.pad_targets(cands)
    batch = sd.sequence_logprobs_from_logprobs(be.tf_logprobs(e.token_ids, e.continuous, tin), tout)
    for c, got in zip(cands, batch):
        a_in, a_out = sd.pad_targets([c])
        alone = sd.sequence_logprobs_from_logprobs(be.tf_logprobs(e.token_ids, e.continuous, a_in), a_out)[0]
        assert abs(alone - got) < 1e-12


# =====================================================================================================================
# 7. rejection-token removal, 8/9. repetitions, 10. ambiguity
# =====================================================================================================================
def test_final_outputs_never_contain_the_rejection_id_pad_bos_or_eos_in_the_plumbing_pipeline():
    lm = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    be = FakeBackend(lm)
    for e in fixture_examples().values():
        r = sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)
        for c in r.candidates:
            assert all(0 <= t <= 43 for t in c.tokens), c.tokens
        for sysname, preds in sp.systems_from_results([r], None).items():
            if preds is not None:
                assert all(0 <= t <= 43 for t in preds[e.sample_id])


def test_evaluator_flags_a_system_that_leaks_the_rejection_token():
    ex = list(fixture_examples().values())[:2]
    good = {e.sample_id: e.target.tolist() for e in ex}
    leaky = {ex[0].sample_id: ex[0].target.tolist() + [44], ex[1].sample_id: ex[1].target.tolist()}
    assert sev.evaluate_system(good, ex)["edge_cases"]["rejection_token_suppression_pct"] == 100.0
    assert sev.evaluate_system(leaky, ex)["edge_cases"]["rejection_token_suppression_pct"] == 50.0


def test_evaluator_rewards_preserved_consecutive_repeats_and_penalises_spurious_ones():
    fx = fixture_examples()
    sep, single = fx["repeat_please_separated"], fx["single_please_long_hold"]
    ex = [sep, single]
    perfect = {sep.sample_id: sep.target.tolist(), single.sample_id: single.target.tolist()}
    collapse = {sep.sample_id: single.target.tolist(), single.sample_id: single.target.tolist()}        # dedup-everything
    double = {sep.sample_id: sep.target.tolist(), single.sample_id: sep.target.tolist()}                  # always double
    m = lambda p: sev.evaluate_system(p, ex)["edge_cases"]                                                # noqa: E731
    assert m(perfect)["consecutive_repetition"]["preserved_pct"] == 100 and m(perfect)["spurious_repeat_rate_pct"] == 0
    assert m(collapse)["consecutive_repetition"]["preserved_pct"] == 0
    assert m(double)["consecutive_repetition"]["preserved_pct"] == 100 and m(double)["spurious_repeat_rate_pct"] == 100


def test_nonconsecutive_repeats_survive_decoding_and_are_counted_by_the_evaluator():
    a, b = 11, 22
    assert sd.ctc_prefix_beam_search(one_hot_logp([a, a, BLANK, b, BLANK, a, a]), 5)[0][0] == (a, b, a)     # i need help ... i need help
    assert sd.repeat_counts([a, b, a]) == (0, 1) and sd.repeat_counts([a, a, b, a]) == (1, 1)
    fx = fixture_examples()["emergency_non_consecutive"]
    ok = sev.evaluate_system({fx.sample_id: fx.target.tolist()}, [fx])["edge_cases"]["nonconsecutive_repetition"]
    bad = sev.evaluate_system({fx.sample_id: sorted(set(fx.target.tolist()), key=fx.target.tolist().index)}, [fx])["edge_cases"]["nonconsecutive_repetition"]
    assert ok["recall_pct"] == 100 and bad["recall_pct"] == 0


def test_baseline_cannot_pass_both_merged_repeat_and_long_hold_fixtures_ceiling_is_80_percent():
    fx = fixture_examples()
    ls = seq_data.LoadedSplit("fixtures", "", "", list(fx.values()), [])
    amb = seq_data.ambiguity_audit(ls.examples)
    assert amb["exact_input"]["conflicting_groups"] == 4 and amb["exact_input"]["ceiling_exact_pct"] == 80.0
    base = sev.evaluate_system(sev.baseline_predictions(ls.examples), ls.examples)["overall"]
    assert base["exact_match_pct"] == 40.0 and base["exact_match_pct"] <= amb["exact_input"]["ceiling_exact_pct"]


def test_ambiguity_audit_detects_identical_evidence_with_different_targets():
    a = parse(raw_record(sample_id="a"))
    b = parse(raw_record(sample_id="b", clean_sequence=["again", "again"]))        # same input, different intended output
    c = parse(raw_record(sample_id="c"))
    res = seq_data.ambiguity_audit([a, b, c])
    assert res["exact_input"]["conflicting_groups"] == 1 and res["exact_input"]["examples_in_conflicting_groups"] == 3
    assert res["exact_input"]["ceiling_exact_pct"] == round(100 * 2 / 3, 3)         # best possible: pick the majority target


# =====================================================================================================================
# 11. train / validation / test separation, 12. no ground-truth leakage
# =====================================================================================================================
def test_split_integrity_check_detects_template_and_stream_leakage():
    mk = lambda sid, tid, split, **o: parse(raw_record(sample_id=sid, template_id=tid, split=split, **o), split)   # noqa: E731
    tr = seq_data.LoadedSplit("train", "", "", [mk("a", "T1", "train")], [])
    va = seq_data.LoadedSplit("validation", "", "", [mk("b", "T2", "validation", timestamps_seconds=[0.0, 0.1, 0.2, 0.35])], [])
    te = seq_data.LoadedSplit("test", "", "", [mk("c", "T3", "test", timestamps_seconds=[0.0, 0.1, 0.2, 0.4])], [])
    assert seq_data.check_split_integrity({"train": tr, "validation": va, "test": te})["ok"]
    leak = seq_data.LoadedSplit("test", "", "", [mk("c", "T1", "test", timestamps_seconds=[0.0, 0.1, 0.2, 0.4])], [])      # shares a template with train
    assert not seq_data.check_split_integrity({"train": tr, "validation": va, "test": leak})["ok"]
    same_stream = seq_data.LoadedSplit("test", "", "", [mk("c", "T9", "test")], [])                                      # identical input to train
    assert not seq_data.check_split_integrity({"train": tr, "validation": va, "test": same_stream})["ok"]


def test_real_dataset_splits_are_disjoint_when_the_full_files_exist():
    need = [DATA_DIR / seq_data.SPLIT_FILES[n] for n in ("train", "validation", "test")]
    if not all(p.is_file() for p in need):
        skip("full train/val/test splits absent (set ISHA_SEQ_DATA_DIR to the regenerated dataset)")
    rep, loaded = seq_data.dataset_report(DATA_DIR, vocab(), None)
    assert sum(s["rejected"] for s in rep["splits"].values()) == 0
    assert rep["split_integrity"]["ok"] and rep["hashes"]["all_ok"]
    assert all(r["shared_template_ids"] == 0 for k, r in rep["split_integrity"]["pairs"].items() if "fixtures" not in k)


def test_no_ground_truth_reaches_inference_code_paths():
    import inspect
    forbidden = {"target", "clean", "clean_sequence", "reference", "ref", "labels", "meta", "oracle"}
    for fn in (sp.generate, sd.candidate_feature_matrix, sp.systems_from_results, sd.ctc_prefix_beam_search,
               sd.transformer_greedy_decode, sd.pick_by_joint_score, sd.pick_by_reranker, sp.Backend.ctc_logprobs, sp.Backend.tf_logprobs):
        assert not (set(inspect.signature(fn).parameters) & forbidden), (fn.__name__, inspect.signature(fn))
    assert "target" in inspect.signature(sp.label_candidates).parameters          # the ONE place labels are assigned
    exs = list(fixture_examples().values())[:3]
    inf = seq_batching.collate(exs, with_targets=False)
    assert set(inf) == {"token_ids", "continuous", "lengths", "src_pad_mask"}       # no target-derived array in an inference batch
    assert set(seq_batching.collate(exs)) <= set(seq_batching.MODEL_BATCH_KEYS)     # meta / top-3 never enter any batch


def test_candidate_features_and_selection_do_not_depend_on_the_reference_sequence():
    lm = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    be = FakeBackend(lm)
    e = fixture_examples()["repeat_please_separated"]
    r1 = sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)
    other = fixture_examples()["single_again_long_hold"]
    r2 = sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)                 # same input again
    assert np.array_equal(r1.features, r2.features) and [c.tokens for c in r1.candidates] == [c.tokens for c in r2.candidates]
    labelled = sp.label_candidates(sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm), other.target)
    assert np.array_equal(labelled.features, r1.features) and labelled.labels is not None   # labels attach AFTER, features unchanged


# =====================================================================================================================
# reranker plumbing and evaluator behaviour
# =====================================================================================================================
def test_candidate_feature_definitions_on_a_hand_checked_example():
    lm = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    ids = np.array([0, 0, 0, 44, 1, 1], dtype=np.int64)
    conf = np.array([0.9, 0.7, 0.8, 0.2, 0.6, 0.6])
    one = sd.Candidate((0, 1), -1.0, -2.0)
    two = sd.Candidate((0, 0, 1), -3.0, -4.0)
    X = sd.candidate_feature_matrix([one, two], ids, conf, lm)
    f = {n: X[:, i] for i, n in enumerate(sd.CANDIDATE_FEATURES)}
    assert np.allclose(f["joint_neural_score"], [0.55 * -1 + 0.45 * -2, 0.55 * -3 + 0.45 * -4])
    assert list(f["candidate_length"]) == [2, 3] and np.allclose(f["length_ratio"], [2 / 5, 3 / 5])     # 5 non-rejected frames
    assert np.allclose(f["rejected_token_ratio"], 1 / 6)
    assert list(f["consecutive_repeat_count"]) == [0, 1]
    assert np.allclose(f["matched_token_fraction"], [1.0, 2 / 3])           # the second "0" has no second input run to match
    assert np.isclose(f["mean_matched_confidence"][0], np.mean([0.8, 0.6])) and np.isclose(f["mean_matched_run_length"][0], 2.5)
    assert list(f["ctc_gap_to_best"]) == [0.0, -2.0]


def test_validity_report_flags_an_untrainable_reranker_instead_of_manufacturing_one():
    rep = sd.validity_report([np.array([0, 0, 0])] * 500)                   # no positives at all
    assert rep["positives"] == 0 and not rep["enough_to_train"] and rep["oracle_candidate_recall_pct"] == 0.0
    ok = sd.validity_report([np.array([1, 0, 0, 0, 0, 0])] * 500)
    assert ok["enough_to_train"] and ok["positive_fraction"] == round(1 / 6, 4)


def test_reranker_sklearn_backend_fits_saves_loads_and_picks_the_highest_probability(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, len(sd.CANDIDATE_FEATURES)))
    y = (X[:, 0] + 0.2 * rng.normal(size=600) > 0.5).astype(int)
    rr = sd.RerankerBackend.fit(X, y, "sklearn_hist_gradient_boosting")
    path = rr.save(tmp_path)
    again = sd.RerankerBackend.load(path)
    assert path.endswith("isha_seq_reranker.sklearn.joblib") and np.allclose(rr.score(X), again.score(X))
    cands = [sd.Candidate((i,), 0.0, 0.0) for i in range(4)]
    Xu = X[:4]
    assert pick_index(cands, Xu, again) == int(np.argmax(again.score(Xu)))


def pick_index(cands, X, rr):
    return cands.index(sd.pick_by_reranker(cands, X, rr))


def test_reranker_xgboost_backend_when_installed(tmp_path):
    if find_spec("xgboost") is None:
        skip("xgboost is not installed in this environment (the sklearn fallback is tested instead)")
    X = np.random.default_rng(1).normal(size=(300, len(sd.CANDIDATE_FEATURES)))
    y = (X[:, 0] > 0).astype(int)
    rr = sd.RerankerBackend.fit(X, y, "xgboost")
    path = rr.save(tmp_path)
    assert path.endswith("isha_seq_reranker.json") and np.allclose(rr.score(X), sd.RerankerBackend.load(path).score(X), atol=1e-6)


def test_untrained_systems_are_reported_as_not_trained_and_partial_systems_are_refused():
    ex = list(fixture_examples().values())[:3]
    assert sev.evaluate_system(None, ex) == sev.NOT_TRAINED
    assert raises(KeyError, lambda: sev.evaluate_system({ex[0].sample_id: [0]}, ex))
    rep = sev.build_report({"full_ensemble": {"fixtures": None}}, {"fixtures": ex}, vocab())
    assert rep["systems"]["full_ensemble"]["fixtures"] == "NOT TRAINED"
    assert "NOT TRAINED" in sev.format_markdown(rep, "fixtures") and "SYNTHETIC" in rep["note"]


def test_pipeline_plumbing_with_a_fake_backend_assembles_all_systems_without_labels_at_inference():
    """PLUMBING ONLY: the fake backend is not a model, so no quality claim is made."""
    lm = BigramLM.load(MODEL_DIR / "isha_seq_lm.json")
    be = FakeBackend(lm)
    ex = list(fixture_examples().values())
    res = [sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm) for e in ex]
    assert all(r.labels is None for r in res)
    systems = sp.systems_from_results(res, None)
    assert systems["full_ensemble"] is None                                  # no reranker -> NOT TRAINED, not substituted
    assert set(systems["bigru_ctc"]) == {e.sample_id for e in ex}


# =====================================================================================================================
# 13. graceful behaviour when Phase 2 artifacts are absent (the live app must never depend on them)
# =====================================================================================================================
def test_phase1_app_works_without_any_phase2_artifacts():
    from helpers import make_client
    assert not (MODEL_DIR / "isha_seq_bigru_ctc.onnx").is_file() or HAS_TRAINED
    assert make_client().get("/api/health").status_code == 200
    src = (ROOT / "app" / "api" / "sign.py").read_text(encoding="utf-8") + (ROOT / "app" / "inference" / "pipeline.py").read_text(encoding="utf-8")
    assert "sequence_corrector" not in src and "seq_features" not in src         # unvalidated corrector is NOT wired into the live endpoint


PHASE1_ONNX_SHA256 = "00b5b02d8e0cb3fcc531595c39ea3b04a0e75b0cc5739cc0d6b40e171550ec39"      # hash of models/isha_sign.onnx in the original archive


def test_phase1_model_and_labels_are_untouched():
    import hashlib
    assert hashlib.sha256((MODEL_DIR / "isha_sign.onnx").read_bytes()).hexdigest() == PHASE1_ONNX_SHA256
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["labels"]
    assert len(labels) == 44 and hashlib.sha256(json.dumps(labels, ensure_ascii=False).encode()).hexdigest().startswith("11b079fc48317ea7")


def test_training_script_without_torch_fails_with_a_clear_message_but_torch_free_stages_import():
    import train_seq_ensemble as T
    if HAS_TORCH:
        skip("torch is installed; this test covers only the torch-less environment")
    try:
        T.require_torch()
    except SystemExit as e:
        assert "PyTorch is not installed" in str(e)
    else:
        raise AssertionError("expected SystemExit")
    assert T.parse_args(["--stage", "validate"]).seed == 42


def test_dataset_is_regenerable_and_matches_the_manifest_when_slow_tests_are_enabled(tmp_path):
    if os.environ.get("ISHA_RUN_SLOW") != "1":
        skip("slow (about 40 s, 570 MB): set ISHA_RUN_SLOW=1 to regenerate the dataset and verify every SHA-256 against the manifest")
    import subprocess
    out = tmp_path / "regen"
    out.mkdir()
    subprocess.run([sys.executable, str(ROOT / "training" / "generate_seq_dataset.py"), "--labels-path", str(MODEL_DIR / "labels.json"),
                    "--out-dir", str(out)], check=True, capture_output=True)
    assert seq_data.verify_manifest_hashes(out, DATA_DIR / "isha_seq_manifest.json")["all_ok"]


# =====================================================================================================================
# torch / ONNX tests (run only where those packages exist)
# =====================================================================================================================
def test_torch_checkpoint_round_trip_and_resume_state(tmp_path):
    if not HAS_TORCH:
        skip("PyTorch is not installed in this environment (runs in Colab / any torch environment)")
    import torch
    import train_seq_ensemble as T
    from seq_models import CTC_DEFAULTS, BiGRUCTC
    args = T.parse_args(["--work-dir", str(tmp_path)])
    m = BiGRUCTC(**CTC_DEFAULTS)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    T.save_ckpt(tmp_path / "c.pt", m, opt, None, {"epoch": 3, "best_wer": 12.5}, args)
    m2 = BiGRUCTC(**CTC_DEFAULTS)
    state = T.load_ckpt(tmp_path / "c.pt", m2, torch.optim.AdamW(m2.parameters(), lr=1e-3))
    assert state == {"epoch": 3, "best_wer": 12.5}
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))


def test_untrained_models_export_to_valid_onnx_with_numerical_parity(tmp_path):
    """Export-path test on throw-away UNTRAINED models (never written as production artifacts)."""
    if not (HAS_TORCH and HAS_ONNX):
        skip("needs torch + onnx + onnxruntime (not installed here); the Colab smoke stage runs the same round trip")
    import seq_export
    from seq_models import CTC_DEFAULTS, TRANSFORMER_DEFAULTS, BiGRUCTC, TinySeq2Seq
    cm, tm = BiGRUCTC(**CTC_DEFAULTS).eval(), TinySeq2Seq(**TRANSFORMER_DEFAULTS).eval()
    seq_export.export_ctc(cm, tmp_path / "c.onnx"); seq_export.export_transformer(tm, tmp_path / "t.onnx")
    assert seq_export.check_onnx(tmp_path / "c.onnx")["checker"] == "passed" and seq_export.check_onnx(tmp_path / "t.onnx")["checker"] == "passed"
    exs = list(fixture_examples().values())
    rep = seq_export.parity_report(cm, tm, tmp_path / "c.onnx", tmp_path / "t.onnx", exs)
    assert rep["all_passed"], rep


def test_torch_ctc_loss_agrees_with_the_numpy_reference_forward_algorithm():
    if not HAS_TORCH:
        skip("PyTorch is not installed in this environment")
    import torch
    rng = np.random.default_rng(1)
    for _ in range(5):
        T = int(rng.integers(6, 14))
        lp = sd.log_softmax(rng.normal(size=(T, 45)))
        tgt = rng.integers(0, 44, size=int(rng.integers(1, 4))).tolist()
        got = float(torch.nn.CTCLoss(blank=44, reduction="sum")(torch.tensor(lp, dtype=torch.float32)[:, None, :], torch.tensor([tgt]),
                                                                torch.tensor([T]), torch.tensor([len(tgt)])))
        assert abs(got + sd.ctc_sequence_logprob(lp, tgt, 44)) < 1e-3


# =====================================================================================================================
# TRAINED-artifact tests (skipped until models/ contains the exported ensemble)
# =====================================================================================================================
def _trained_backend_and_lm():
    if not HAS_TRAINED:
        skip("trained ONNX artifacts are not in models/ (the ensemble has not been trained/exported in this environment)")
    if not HAS_ONNX:
        skip("onnxruntime is not installed")
    return sp.OnnxBackend(MODEL_DIR), BigramLM.load(MODEL_DIR / "isha_seq_lm.json")


def _trained_reranker():
    for n in ("isha_seq_reranker.json", "isha_seq_reranker.sklearn.joblib"):
        if (MODEL_DIR / n).is_file():
            return sd.RerankerBackend.load(MODEL_DIR / n)
    return None


def _correct(be, lm, rr, e):
    r = sp.generate(be, e.sample_id, e.template_id, e.token_ids, e.continuous, lm)
    return list((sd.pick_by_reranker(r.candidates, r.features, rr) if rr is not None else sd.pick_by_joint_score(r.candidates)).tokens)


def test_trained_ensemble_loads_and_matches_pytorch_parity_report_if_present():
    _trained_backend_and_lm()
    rep = MODEL_DIR.parent / "reports" / "onnx_export_report.json"
    if not rep.is_file():
        skip("reports/onnx_export_report.json missing: run --stage export")
    data = json.loads(rep.read_text(encoding="utf-8"))
    assert data["parity"]["all_passed"] and data["parity"]["n_inputs"] >= 50
    assert data["checker"]["bigru_ctc"]["checker"] == "passed" and data["checker"]["transformer"]["checker"] == "passed"


def test_trained_ensemble_preserves_distinguishable_repetitions_and_never_outputs_rejection():
    be, lm = _trained_backend_and_lm()
    rr = _trained_reranker()
    fx = fixture_examples()
    must = [k for k in fx if k.endswith("_separated")] + ["emergency_non_consecutive", "non_consecutive_please", "emergency_triple_request"]
    must += [k for k in fx if k.startswith("single_")]
    failures = {}
    for k in must:
        out = _correct(be, lm, rr, fx[k])
        assert all(0 <= t <= 43 for t in out)                                 # no {nothing is predicted} / special ids in the output
        if out != fx[k].target.tolist():
            failures[k] = out
    assert not failures, f"repetition/hold fixtures the trained ensemble got wrong: {failures}"
    # the *_merged fixtures are information-theoretically identical to single long holds: nothing is asserted about them


def test_trained_ensemble_cpu_latency_per_utterance_is_under_50ms_at_median():
    be, lm = _trained_backend_and_lm()
    rr = _trained_reranker()
    e = max(fixture_examples().values(), key=lambda x: x.num_frames)
    for _ in range(3):
        _correct(be, lm, rr, e)
    ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        _correct(be, lm, rr, e)
        ms.append((time.perf_counter() - t0) * 1000)
    assert float(np.median(ms)) < 50, f"median {np.median(ms):.1f} ms"


# =====================================================================================================================
# Colab deliverables: notebook, requirements, README
# =====================================================================================================================
def test_colab_notebook_is_valid_json_with_compilable_cells_and_required_steps():
    nb = json.loads((ROOT / "training" / "colab_train_seq_ensemble.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(code):
        compile(src, f"cell{i}", "exec")                                              # syntax-checks every cell
        assert not any(l.lstrip().startswith(("!", "%")) for l in src.splitlines())    # no shell/magic lines
    text = "\n".join(code) + "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for needle in ("torch.cuda.is_available", "files.upload", "drive.mount", "requirements-colab.txt", '"smoke"', '"validate"', '"ctc"',
                   '"transformer"', '"rerank"', '"evaluate"', '"export"', '"package"', "--resume", "files.download", "pytest", "sys.version"):
        assert needle in text, needle
    assert "synthetic" in text.lower() and "not real webcam" in text.lower().replace("**", "")


def test_requirements_cover_every_third_party_import_of_the_pipeline():
    import ast
    stdlib = set(sys.stdlib_module_names)
    mods = ["train_seq_ensemble", "seq_data", "seq_decode", "seq_evaluate", "seq_pipeline", "seq_batching", "seq_export", "seq_smoke", "seq_models"]
    found = set()
    for m in mods:
        for node in ast.walk(ast.parse((ROOT / "training" / f"{m}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module.split(".")[0])
    local = {"app", "seq_data", "seq_decode", "seq_evaluate", "seq_pipeline", "seq_batching", "seq_export", "seq_smoke", "seq_models",
             "seq_lm", "seq_features", "seq_eval", "train_seq_ensemble", "__future__"}
    third = {m for m in found if m not in stdlib and m not in local}
    req = (ROOT / "training" / "requirements-colab.txt").read_text(encoding="utf-8").lower()
    pip_name = {"sklearn": "scikit-learn", "torch": "torch", "onnx": "onnx", "onnxruntime": "onnxruntime", "numpy": "numpy",
                "xgboost": "xgboost", "joblib": "scikit-learn", "onnxscript": "onnxscript"}
    for mod in sorted(third):
        assert pip_name.get(mod, mod) in req or mod == "torch", f"{mod} is imported but not in requirements-colab.txt"
    assert "torch" in req and "do not reinstall" in req.lower()          # torch deliberately NOT pinned for Colab, and explained


def test_colab_readme_states_the_honest_status_and_exact_steps():
    text = (ROOT / "training" / "README_PHASE2B_COLAB.md").read_text(encoding="utf-8")
    for needle in ("synthetic", "never executed", "Not produced yet", "Runtime > Change runtime type", "SOURCE = \"upload\"",
                   "SOURCE = \"drive\"", "--stage smoke", "--resume", "NOT TRAINED", "SHA-256"):
        assert needle in text, needle
