#!/usr/bin/env python3
"""Strict loader / validator for the Phase 2 synthetic sequence dataset (torch-free).

* Converts label STRINGS to canonical ids through ``models/labels.json`` (never sorted, never recreated).
* Rejects malformed records with their ids and reasons. Nothing is silently repaired (an unknown label rejects
  the whole record).
* Keeps model inputs and ORACLE metadata structurally apart: an :class:`Example` carries ``token_ids`` /
  ``continuous`` (+ preserved-but-unused ``top3_*``) / ``target`` for the model path and everything the generator
  knows about the ground truth in ``meta`` (used only to slice evaluation metrics).
* Verifies file hashes against the manifest, split integrity (sample ids, template ids, input streams) and
  measures how much of the data is ambiguous (identical evidence, different targets).

SYNTHETIC DATA: nothing computed here says anything about real webcam / real-signer accuracy.

    python training/seq_data.py --data-dir data/processed --labels models/labels.json --report reports/dataset_validation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.inference.seq_features import (INPUT_VOCAB_SIZE, NUM_SIGNS, REJECT_ID, REJECT_TOKEN, Vocabulary,  # noqa: E402
                                         frame_features, load_vocabulary)

SCHEMA_VERSION = "isha_seq_v1"
SPLIT_FILES = {"train": "isha_seq_train.jsonl", "validation": "isha_seq_val.jsonl", "test": "isha_seq_test.jsonl",
               "fixtures": "isha_seq_fixtures.jsonl"}
EXPECTED_SPLIT_FIELD = {"train": "train", "validation": "validation", "test": "test"}     # fixtures: not checked
MAX_FRAMES = 1024            # sinusoidal position tables in the models are built for this length
REQUIRED_FIELDS = ("sample_id", "split", "clean_sequence", "raw_frame_stream", "raw_tokens", "timestamps_seconds",
                   "confidence_scores", "top3_predictions", "noise_events", "scenario_type", "schema_version")
# Fields the generator derives FROM the ground truth. They may be read to slice metrics, never as model input.
ORACLE_FIELDS = ("sign_alignment", "oracle_frame_alignment", "noise_events", "diagnostics", "clean_sequence_id",
                 "scenario_type", "timing_profile", "generation_seed", "template_id")


class RecordError(ValueError):
    """A dataset record that violates the schema or vocabulary contract."""


@dataclass
class Example:
    """One utterance. ``token_ids``/``continuous`` are the ONLY fields a correction model may consume."""
    sample_id: str
    template_id: str
    split: str
    token_ids: np.ndarray                     # int64 [T], 0..43 signs, 44 = {nothing is predicted}
    continuous: np.ndarray                    # float32 [T, 7] (see seq_features.FEATURE_NAMES)
    target: np.ndarray                        # int64 [L], strictly 0..43 (training label; never an input)
    top3_ids: np.ndarray                      # int16 [T, 3]  PRESERVED raw input, not consumed by any model here
    top3_scores: np.ndarray                   # float32 [T, 3]
    meta: dict = field(default_factory=dict)  # ORACLE / evaluation-slicing only

    @property
    def num_frames(self) -> int:
        return int(len(self.token_ids))


@dataclass
class LoadedSplit:
    name: str
    path: str
    sha256: str
    examples: list
    rejected: list                            # [{"sample_id", "line", "reason"}]
    lines: int = 0

    def summary(self) -> dict:
        return {"file": Path(self.path).name, "sha256": self.sha256, "lines": self.lines,
                "accepted": len(self.examples), "rejected": len(self.rejected),
                "rejected_records": self.rejected[:50]}


# ------------------------------------------------------------------------------------------------ hashing
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest_hashes(data_dir: str | Path, manifest_path: str | Path | None = None) -> dict:
    """Compare every file listed in the manifest with its real SHA-256. Missing files are reported, not skipped."""
    data_dir = Path(data_dir)
    manifest_path = Path(manifest_path) if manifest_path else data_dir / "isha_seq_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {}
    for name, info in manifest["files"].items():
        p = data_dir / name
        if not p.is_file():
            rows[name] = {"status": "missing", "expected": info["sha256"]}
            continue
        actual = sha256_file(p)
        rows[name] = {"status": "ok" if actual == info["sha256"] else "MISMATCH", "expected": info["sha256"], "actual": actual}
    return {"manifest": str(manifest_path), "files": rows,
            "all_ok": all(r["status"] == "ok" for r in rows.values()),
            "n_ok": sum(r["status"] == "ok" for r in rows.values()), "n_files": len(rows)}


# ------------------------------------------------------------------------------------------------ parsing
def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_record(rec: dict, vocab: Vocabulary, expected_split: str | None = None) -> Example:
    """Validate one decoded JSON record and convert it. Raises :class:`RecordError` with a precise reason."""
    if not isinstance(rec, dict):
        raise RecordError("record is not a JSON object")
    missing = [k for k in REQUIRED_FIELDS if k not in rec]
    if missing:
        raise RecordError(f"missing fields: {missing}")
    if rec["schema_version"] != SCHEMA_VERSION:
        raise RecordError(f"schema_version {rec['schema_version']!r} != {SCHEMA_VERSION!r}")
    if expected_split is not None and rec["split"] != expected_split:
        raise RecordError(f"split field {rec['split']!r} but the record is in the {expected_split!r} file")

    tokens, conf, ts = rec["raw_tokens"], rec["confidence_scores"], rec["timestamps_seconds"]
    stream, top3, clean = rec["raw_frame_stream"], rec["top3_predictions"], rec["clean_sequence"]
    for name, seq in (("raw_tokens", tokens), ("confidence_scores", conf), ("timestamps_seconds", ts),
                      ("raw_frame_stream", stream), ("top3_predictions", top3), ("clean_sequence", clean)):
        if not isinstance(seq, list):
            raise RecordError(f"{name} is not a list")
    T = len(tokens)
    if T == 0:
        raise RecordError("empty frame stream")
    if T > MAX_FRAMES:
        raise RecordError(f"{T} frames exceeds the supported maximum {MAX_FRAMES}")
    if not (len(conf) == len(ts) == len(stream) == len(top3) == T):
        raise RecordError(f"parallel arrays differ in length: tokens={T} conf={len(conf)} ts={len(ts)} "
                          f"stream={len(stream)} top3={len(top3)}")
    if not all(_is_num(c) for c in conf) or not all(_is_num(t) for t in ts):
        raise RecordError("non-numeric or non-finite confidence/timestamp")
    if any(not (0.0 <= c <= 1.0) for c in conf):
        raise RecordError("confidence outside [0, 1]")
    if any(b < a for a, b in zip(ts, ts[1:])):
        raise RecordError("timestamps are not non-decreasing")

    # input tokens: label strings (or the rejection string). Unknown labels are NEVER repaired.
    ids = []
    for i, t in enumerate(tokens):
        if t == REJECT_TOKEN:
            ids.append(REJECT_ID)
        elif isinstance(t, str) and t in vocab.label_to_id:
            ids.append(vocab.label_to_id[t])
        else:
            raise RecordError(f"unknown input label {t!r} at frame {i}")
    # raw_frame_stream must agree with the flat arrays (guards against a corrupted / hand-edited line)
    for i, fr in enumerate(stream):
        if not isinstance(fr, dict) or fr.get("prediction") != tokens[i]:
            raise RecordError(f"raw_frame_stream[{i}].prediction disagrees with raw_tokens[{i}]")
        if fr.get("timestamp") != ts[i] or fr.get("confidence") != conf[i]:
            raise RecordError(f"raw_frame_stream[{i}] timestamp/confidence disagree with the flat arrays")
        if bool(fr.get("accepted")) != (ids[i] != REJECT_ID):
            raise RecordError(f"raw_frame_stream[{i}].accepted disagrees with the token")

    # targets: strictly signs 0..43; the rejection token is input-only
    if len(clean) == 0:
        raise RecordError("empty clean_sequence")
    target = []
    for j, t in enumerate(clean):
        if t == REJECT_TOKEN:
            raise RecordError(f"clean_sequence[{j}] is the rejection token (input-only)")
        if not (isinstance(t, str) and t in vocab.label_to_id):
            raise RecordError(f"unknown target label {t!r} at position {j}")
        target.append(vocab.label_to_id[t])

    # top-3: preserved (padded with -1/0 where fewer than three), validated, never consumed by the models
    t3i = np.full((T, 3), -1, dtype=np.int16)
    t3s = np.zeros((T, 3), dtype=np.float32)
    for i, alts in enumerate(top3):
        if alts is None:
            # The generator writes ``None`` for a REJECTED frame on which the classifier had no guess at all. That is
            # legitimate there; an accepted frame always has a top-3, so ``None`` on one is a genuine defect.
            if ids[i] != REJECT_ID:
                raise RecordError(f"top3_predictions[{i}] is null on an accepted frame")
            continue
        if not isinstance(alts, list) or len(alts) > 3:
            raise RecordError(f"top3_predictions[{i}] malformed")
        for k, pair in enumerate(alts):
            if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and pair[0] in vocab.label_to_id and _is_num(pair[1]) and 0.0 <= pair[1] <= 1.0):
                raise RecordError(f"top3_predictions[{i}][{k}] malformed or unknown label")
            t3i[i, k], t3s[i, k] = vocab.label_to_id[pair[0]], pair[1]

    _, cont = frame_features(ids, conf, ts)            # the shared feature contract (raises ValueError on bad data)
    pairs = (rec.get("diagnostics") or {}).get("intentional_repetition_pairs") or []
    meta = {"scenario_type": rec["scenario_type"],
            "event_types": tuple(sorted({e.get("type", "?") for e in rec["noise_events"]})),
            "has_visually_merged_pair": any(p.get("visually_merged") for p in pairs),
            "clean_sequence_id": rec.get("clean_sequence_id"), "timing_profile": rec.get("timing_profile"),
            "n_clean": len(target)}
    return Example(sample_id=str(rec["sample_id"]), template_id=str(rec.get("template_id", "")), split=str(rec["split"]),
                   token_ids=np.asarray(ids, dtype=np.int64), continuous=cont,
                   target=np.asarray(target, dtype=np.int64), top3_ids=t3i, top3_scores=t3s, meta=meta)


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, str]]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                yield n, line


def load_split(path: str | Path, vocab: Vocabulary, name: str, max_records: int | None = None,
               cache_dir: str | Path | None = None) -> LoadedSplit:
    """Parse one split strictly. ``cache_dir`` caches the parsed result keyed by the file's SHA-256 (+ vocabulary)."""
    path = Path(path)
    digest = sha256_file(path)
    cache = None
    if cache_dir is not None and max_records is None:
        key = hashlib.sha256((digest + "|" + "|".join(vocab.labels)).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"seqcache_{name}_{key}.pkl"
        if cache.is_file():
            with open(cache, "rb") as f:
                return pickle.load(f)
    expected = EXPECTED_SPLIT_FIELD.get(name)
    examples, rejected, n_lines = [], [], 0
    for n, line in iter_jsonl(path):
        n_lines += 1
        sid = None
        try:
            rec = json.loads(line)
            sid = rec.get("sample_id") if isinstance(rec, dict) else None
            examples.append(parse_record(rec, vocab, expected))
        except (RecordError, ValueError) as exc:          # json errors and feature-contract errors are ValueError too
            rejected.append({"sample_id": sid, "line": n, "reason": str(exc)})
        if max_records is not None and n_lines >= max_records:
            break
    seen = Counter(e.sample_id for e in examples)
    dup = {s for s, c in seen.items() if c > 1}
    if dup:                                               # duplicate ids inside a file are a data defect: drop both
        for s in sorted(dup):
            rejected.append({"sample_id": s, "line": None, "reason": f"duplicate sample_id inside {path.name}"})
        examples = [e for e in examples if e.sample_id not in dup]
    out = LoadedSplit(name, str(path), digest, examples, rejected, n_lines)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


# ------------------------------------------------------------------------------------------------ integrity
def _input_key(e: Example) -> bytes:
    """Hash of everything a model sees for one utterance (ids + all continuous features)."""
    return hashlib.sha1(e.token_ids.tobytes() + np.round(e.continuous, 6).tobytes()).digest()


def check_split_integrity(splits: dict[str, LoadedSplit]) -> dict:
    """Disjointness of sample ids / template ids / input streams across train, validation, test and the fixtures."""
    names = [n for n in ("train", "validation", "test", "fixtures") if n in splits]
    sample, tmpl, seqid, inputs = ({n: set() for n in names} for _ in range(4))
    for n in names:
        for e in splits[n].examples:
            sample[n].add(e.sample_id); tmpl[n].add(e.template_id)
            if e.meta.get("clean_sequence_id"):
                seqid[n].add(e.meta["clean_sequence_id"])
            inputs[n].add(_input_key(e))
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    out = {"pairs": {}, "ok": True}
    for a, b in pairs:
        row = {"shared_sample_ids": len(sample[a] & sample[b]), "shared_template_ids": len(tmpl[a] & tmpl[b]),
               "shared_identical_input_streams": len(inputs[a] & inputs[b]),
               "shared_clean_sequence_ids (informational: the same sentence from different templates)": len(seqid[a] & seqid[b])}
        out["pairs"][f"{a}|{b}"] = row
        fixtures_involved = "fixtures" in (a, b)
        # template ids must not leak between the three generated splits; fixtures use their own ids
        if row["shared_sample_ids"] or row["shared_identical_input_streams"] or (not fixtures_involved and row["shared_template_ids"]):
            out["ok"] = False
    out["template_counts"] = {n: len(tmpl[n]) for n in names}
    return out


def ambiguity_audit(examples: list[Example]) -> dict:
    """How much of ``examples`` is irreducibly ambiguous?

    ``exact_input``: groups of utterances with IDENTICAL model input (ids and all continuous features) but different
    targets. No deterministic system can get more than ``ceiling_exact_pct`` of them exactly right.
    ``token_sequence``: the same question for systems that only see the token sequence (weaker evidence, so a lower or
    equal ceiling). Timing / confidence cues can lift a real system above this second number but never above the first.
    """
    def analyse(keyfn) -> dict:
        groups: dict[bytes, Counter] = defaultdict(Counter)
        for e in examples:
            groups[keyfn(e)][tuple(e.target.tolist())] += 1
        n = len(examples)
        conflicting = [c for c in groups.values() if len(c) > 1]
        best = sum(max(c.values()) for c in groups.values())
        return {"groups": len(groups), "conflicting_groups": len(conflicting),
                "examples_in_conflicting_groups": sum(sum(c.values()) for c in conflicting),
                "ceiling_exact_pct": round(100 * best / max(1, n), 3)}
    return {"n": len(examples),
            "exact_input": analyse(_input_key),
            "token_sequence": analyse(lambda e: e.token_ids.tobytes()),
            "visually_merged_repeat_pairs_in_examples": sum(bool(e.meta.get("has_visually_merged_pair")) for e in examples)}


def _rle_key(e: Example, cap: int | None) -> tuple:
    ids, out, i = e.token_ids, [], 0
    while i < len(ids):
        j = i
        while j < len(ids) and ids[j] == ids[i]:
            j += 1
        out.append((int(ids[i]), (j - i) if cap is None else min(j - i, cap)))
        i = j
    return tuple(out)


def run_length_ambiguity(examples: list[Example], pool: list[Example], cap: int | None = None) -> dict:
    """Near-ambiguity: how many of ``examples`` have run-length-encoded evidence that ALSO occurs (anywhere in ``pool``,
    which should include ``examples``) with a different target? Timing and confidence can still separate such cases;
    this counts evidence collisions, it is not a strict accuracy bound."""
    groups: dict[tuple, set] = defaultdict(set)
    for e in pool:
        groups[_rle_key(e, cap)].add(tuple(e.target.tolist()))
    hit = [e for e in examples if len(groups[_rle_key(e, cap)]) > 1]
    merged = [e for e in examples if e.meta.get("has_visually_merged_pair")]
    return {"run_length_cap": cap, "examples": len(examples), "colliding_with_different_target": len(hit),
            "colliding_pct": round(100 * len(hit) / max(1, len(examples)), 3),
            "visually_merged_repeat_examples": len(merged),
            "visually_merged_colliding": sum(len(groups[_rle_key(e, cap)]) > 1 for e in merged)}


def dataset_report(data_dir: str | Path, vocab: Vocabulary, cache_dir: str | Path | None = None,
                   max_records: int | None = None, splits=("train", "validation", "test", "fixtures")) -> tuple[dict, dict]:
    """Load + validate every split; returns ``(report, {name: LoadedSplit})``."""
    data_dir = Path(data_dir)
    loaded = {}
    for name in splits:
        p = data_dir / SPLIT_FILES[name]
        if p.is_file():
            loaded[name] = load_split(p, vocab, name, max_records, cache_dir)
    report = {"vocabulary": {"n_labels": len(vocab.labels), "labels_sha256": labels_sha256(vocab)},
              "splits": {n: s.summary() for n, s in loaded.items()}}
    if (data_dir / "isha_seq_manifest.json").is_file():
        report["hashes"] = verify_manifest_hashes(data_dir)
    if max_records is None:
        report["split_integrity"] = check_split_integrity(loaded)
    allex = [e for n in ("train", "validation", "test") if n in loaded for e in loaded[n].examples]
    if "test" in loaded:
        report["ambiguity_test_split"] = ambiguity_audit(loaded["test"].examples)
        report["near_ambiguity_test_split"] = {f"cap_{c or 'none'}": run_length_ambiguity(loaded["test"].examples, allex, c)
                                               for c in (None, 3)}
    if "fixtures" in loaded:
        report["ambiguity_fixtures"] = ambiguity_audit(loaded["fixtures"].examples)
    if allex:
        T = [e.num_frames for e in allex]
        L = [len(e.target) for e in allex]
        report["lengths"] = {"frames_min": int(min(T)), "frames_max": int(max(T)), "frames_mean": round(float(np.mean(T)), 2),
                             "target_min": int(min(L)), "target_max": int(max(L)), "target_mean": round(float(np.mean(L)), 2)}
        report["scenario_counts"] = {n: dict(Counter(e.meta["scenario_type"].split("/")[0] for e in s.examples))
                                     for n, s in loaded.items()}
    return report, loaded


def labels_sha256(vocab: Vocabulary) -> str:
    return hashlib.sha256(json.dumps(vocab.labels, ensure_ascii=False).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------ vocabulary
def verify_vocabulary(labels_path: str | Path, onnx_path: str | Path | None = None,
                      bundle_labels_path: str | Path | None = None, provisional_path: str | Path | None = None) -> dict:
    """Check the canonical vocabulary against everything that can be checked. Raises ``RuntimeError`` on any mismatch.

    ``models/labels.json`` is authoritative. The ONNX file carries only the CLASS COUNT (not names), so names are
    additionally compared with the training bundle's ``class_labels.json`` when given.
    """
    vocab = load_vocabulary(labels_path)                       # raises on != 44, duplicates, or the reject string
    res = {"labels_path": str(labels_path), "n_labels": len(vocab.labels), "labels_sha256": labels_sha256(vocab),
           "order": "labels.json index order (never sorted)"}
    if bundle_labels_path and Path(bundle_labels_path).is_file():
        mapping = json.loads(Path(bundle_labels_path).read_text(encoding="utf-8"))
        bad = [n for n, i in mapping.items() if i >= len(vocab.labels) or vocab.labels[i] != n]
        if bad or len(mapping) != NUM_SIGNS:
            raise RuntimeError(f"labels.json disagrees with the training bundle's class_labels.json: {bad[:5]}")
        res["bundle_class_labels"] = "identical index-by-index"
    if provisional_path and Path(provisional_path).is_file():
        prov = json.loads(Path(provisional_path).read_text(encoding="utf-8"))["labels"]
        res["provisional_labels_identical"] = prov == vocab.labels
    if onnx_path and Path(onnx_path).is_file():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        n_out = sess.get_outputs()[0].shape[-1]
        if n_out != NUM_SIGNS:
            raise RuntimeError(f"Phase 1 ONNX has {n_out} output classes, expected {NUM_SIGNS}")
        res["phase1_onnx"] = {"path": str(onnx_path), "output_classes": int(n_out), "sha256": sha256_file(onnx_path)}
    elif onnx_path:
        res["phase1_onnx"] = {"path": str(onnx_path), "status": "not_found: class count NOT verified"}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    ap.add_argument("--onnx", type=Path, default=Path("models/isha_sign.onnx"))
    ap.add_argument("--bundle-labels", type=Path, default=Path("training/artifacts/isha_trained_model_bundle/class_labels.json"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--max-records", type=int, default=None, help="smoke test: only the first N records per split")
    args = ap.parse_args(argv)
    vocab = load_vocabulary(args.labels)
    report = {"vocabulary_check": verify_vocabulary(args.labels, args.onnx, args.bundle_labels)}
    body, _ = dataset_report(args.data_dir, vocab, args.cache_dir, args.max_records)
    report.update(body)
    report["note"] = "synthetic data; not real-world accuracy evidence"
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    rejected = sum(s["rejected"] for s in report["splits"].values())
    return 0 if rejected == 0 and report.get("split_integrity", {}).get("ok", True) else 1


if __name__ == "__main__":
    # Delegate to the imported module so cached pickles reference ``seq_data.*`` (not ``__main__.*``) and stay loadable.
    import seq_data as _seq_data
    raise SystemExit(_seq_data.main())
