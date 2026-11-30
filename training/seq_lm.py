#!/usr/bin/env python3
"""Fit the Stage 3 bigram/unigram LM on the TRAIN split's clean_sequence targets only.

lam and k are chosen on a deterministic template-level holdout carved out of TRAIN (every 10th template_id);
validation and test are never read for fitting or tuning. Validation/test perplexity is reported afterwards
as a sanity number only.

    python training/seq_lm.py --data-dir data/processed --labels models/labels.json --out models/isha_seq_lm.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.inference.seq_features import load_vocabulary  # noqa: E402
from app.inference.seq_lm import BigramLM  # noqa: E402


def read_targets(path, vocab):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append((r["template_id"], vocab.encode_clean(r["clean_sequence"])))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    ap.add_argument("--out", type=Path, default=Path("models/isha_seq_lm.json"))
    args = ap.parse_args(argv)
    vocab = load_vocabulary(args.labels)

    train = read_targets(args.data_dir / "isha_seq_train.jsonl", vocab)
    templates = sorted({t for t, _ in train})
    held = set(templates[::10])
    fit_seqs = [s for t, s in train if t not in held]
    held_seqs = [s for t, s in train if t in held]
    best = None
    for lam, k in itertools.product((0.5, 0.7, 0.85, 0.95), (0.01, 0.1, 0.5)):
        ppl = BigramLM.fit(fit_seqs, lam=lam, k=k).perplexity(held_seqs)
        if best is None or ppl < best[0]:
            best = (ppl, lam, k)
    ppl, lam, k = best
    lm = BigramLM.fit([s for _, s in train], lam=lam, k=k)           # refit on ALL of train with chosen values
    lm.save(args.out)
    report = {"fit_on": "train clean_sequence only", "train_examples": len(train),
              "holdout_templates_in_train": len(held), "chosen": {"lam": lam, "k": k},
              "train_holdout_perplexity": round(ppl, 3)}
    for name, fname in (("validation", "isha_seq_val.jsonl"), ("test", "isha_seq_test.jsonl")):
        p = args.data_dir / fname
        if p.is_file():
            report[f"{name}_perplexity_sanity_only"] = round(lm.perplexity([s for _, s in read_targets(p, vocab)]), 3)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
