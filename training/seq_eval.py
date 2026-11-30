#!/usr/bin/env python3
"""Evaluate sequence-correction systems on the Phase 2 synthetic dataset (system-agnostic harness).

A "system" is a function ``example -> list[int]`` (predicted clean ids 0..43). Currently only Baseline 1 (naive rule
deduplicator) exists; Stage 2A/2B/3 plug in here once trained. Oracle fields (``diagnostics``, ``noise_events``,
``scenario_type``) are read ONLY to slice the metrics, never as system input.

    python training/seq_eval.py --data-dir data/processed --labels models/labels.json --out reports/phase2b_baseline_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.inference.seq_features import REJECT_ID, load_vocabulary  # noqa: E402
from app.inference.sequence_corrector import rule_based_correct  # noqa: E402


def edit_ops(ref, hyp):
    """Return (substitutions, deletions, insertions) of one minimal edit alignment (ties: sub > del > ins)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, S, D, I = n, m, 0, 0, 0
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1
    return S, D, I


def baseline_system(vocab):
    return lambda ex: vocab.encode_clean(rule_based_correct(ex["raw_tokens"]))


def _has_adjacent_repeat(ref): return any(a == b for a, b in zip(ref, ref[1:]))


def _nonconsecutive_labels(ref):
    out = []
    for lab in set(ref):
        pos = [i for i, x in enumerate(ref) if x == lab]
        if len(pos) >= 2 and any(b - a > 1 for a, b in zip(pos, pos[1:])):
            out.append(lab)
    return out


def evaluate(system, examples, vocab):
    tot = defaultdict(int)
    by_scn = defaultdict(lambda: defaultdict(int))
    sub = {k: defaultdict(int) for k in ("consec", "consec_merged", "consec_separated_only", "pause", "oov")}
    nc_hit = nc_tot = leak = 0
    for ex in examples:
        ref = vocab.encode_clean(ex["clean_sequence"])
        hyp = list(system(ex))
        S, D, I = edit_ops(ref, hyp)
        exact = hyp == ref
        leak += any(h < 0 or h >= 44 for h in hyp)
        for acc in (tot, by_scn[ex["scenario_type"].split("/")[0]]):
            acc["n"] += 1; acc["S"] += S; acc["D"] += D; acc["I"] += I; acc["N"] += len(ref); acc["exact"] += exact
        events = {e["type"] for e in ex["noise_events"]}
        pairs = (ex.get("diagnostics") or {}).get("intentional_repetition_pairs") or []
        def add(key): sub[key]["n"] += 1; sub[key]["exact"] += exact; sub[key]["I"] += I
        if _has_adjacent_repeat(ref):
            add("consec")
            add("consec_merged" if any(p.get("visually_merged") for p in pairs) else "consec_separated_only")
        if "pause" in events: add("pause")
        if "unknown_sign" in events: add("oov")
        for lab in _nonconsecutive_labels(ref):
            nc_tot += 1; nc_hit += hyp.count(lab) >= ref.count(lab)

    def pack(a):
        N = max(1, a["N"])
        return {"n": a["n"], "ref_words": a["N"], "wer_pct": round(100 * (a["S"] + a["D"] + a["I"]) / N, 2),
                "sub_rate_pct": round(100 * a["S"] / N, 2), "del_rate_pct": round(100 * a["D"] / N, 2),
                "ins_rate_pct": round(100 * a["I"] / N, 2), "exact_match_pct": round(100 * a["exact"] / max(1, a["n"]), 2)}

    def sp(a): return {"n": a["n"], "exact_match_pct": round(100 * a["exact"] / max(1, a["n"]), 2),
                       "mean_insertions": round(a["I"] / max(1, a["n"]), 3)}
    return {"overall": pack(tot),
            "by_scenario": {k: pack(v) for k, v in sorted(by_scn.items())},
            "edge_cases": {
                "consecutive_repetition": sp(sub["consec"]),
                "consecutive_repetition_with_visually_merged_pair": sp(sub["consec_merged"]),
                "consecutive_repetition_all_pairs_separated": sp(sub["consec_separated_only"]),
                "nonconsecutive_repetition_recall_pct": round(100 * nc_hit / max(1, nc_tot), 2),
                "nonconsecutive_repetition_instances": nc_tot,
                "pause_examples": sp(sub["pause"]),
                "oov_burst_examples": sp(sub["oov"]),
                "nothing_token_leak_rate_pct": round(100 * leak / max(1, tot["n"]), 2)}}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def fixture_table(system, fixtures, vocab):
    rows = []
    for ex in fixtures:
        hyp = vocab.decode(system(ex))
        rows.append({"fixture": ex["scenario_type"], "reference": ex["clean_sequence"], "prediction": hyp,
                     "match": hyp == ex["clean_sequence"], "frames": len(ex["raw_tokens"])})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/phase2b_baseline_eval.json"))
    args = ap.parse_args(argv)
    vocab = load_vocabulary(args.labels)
    system = baseline_system(vocab)
    report = {"system": "baseline_1_naive_rule_deduplicator",
              "note": "synthetic data; not real-world accuracy evidence", "splits": {}}
    for name, fname in (("test", "isha_seq_test.jsonl"), ("validation", "isha_seq_val.jsonl"), ("fixtures", "isha_seq_fixtures.jsonl")):
        p = args.data_dir / fname
        if p.is_file():
            report["splits"][name] = evaluate(system, read_jsonl(p), vocab)
    fx = args.data_dir / "isha_seq_fixtures.jsonl"
    if fx.is_file():
        fixtures = read_jsonl(fx)
        report["fixture_predictions"] = fixture_table(system, fixtures, vocab)
        by = {e["scenario_type"]: e["raw_tokens"] for e in fixtures}
        report["merged_repeat_vs_long_hold_identical_raw_tokens"] = {
            w: by.get(f"fixture/repeat_{w}_merged") == by.get(f"fixture/single_{w}_long_hold")
            for w in ("please", "again", "i_need_help", "understand")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
