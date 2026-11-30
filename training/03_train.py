#!/usr/bin/env python3
"""Train a small MLP on landmark vectors. Run after 02_extract_landmarks.py.

    python training/03_train.py --epochs 200 --seed 0

Makes a stratified 70/15/15 train/val/test split (saved to split.json so 04_evaluate.py
uses the same held-out samples). NOTE: a random split cannot detect leakage between
near-identical photos of the same signer/session. Treat the resulting numbers as an
optimistic in-distribution estimate unless you split by signer.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import common


def stratified_split(y: np.ndarray, seed: int, val=0.15, test=0.15):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_te = max(1, round(len(idx) * test))
        n_va = max(1, round(len(idx) * val))
        te += idx[:n_te].tolist()
        va += idx[n_te:n_te + n_va].tolist()
        tr += idx[n_te + n_va:].tolist()
    return tr, va, te


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--noise", type=float, default=0.02, help="Gaussian noise std for augmentation.")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    import torch.nn as nn

    if not common.LANDMARKS_NPZ.is_file():
        print("error: run 02_extract_landmarks.py first", file=sys.stderr)
        return 2
    torch.manual_seed(args.seed)
    d = np.load(common.LANDMARKS_NPZ, allow_pickle=False)
    X, y, classes = d["X"], d["y"], [str(c) for c in d["classes"]]
    tr, va, te = stratified_split(y, args.seed)
    common.SPLIT_JSON.write_text(json.dumps({"seed": args.seed, "train": tr, "val": va, "test": te}), encoding="utf-8")

    Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr])
    Xv, yv = torch.tensor(X[va]), torch.tensor(y[va])
    model = common.build_mlp(X.shape[1], len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best, best_state, stale, log = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb = Xt[b] + args.noise * torch.randn_like(Xt[b])
            opt.zero_grad()
            loss_fn(model(xb), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v_loss = loss_fn(model(Xv), yv).item()
            v_acc = (model(Xv).argmax(1) == yv).float().mean().item()
        log.append({"epoch": epoch, "val_loss": v_loss, "val_acc": v_acc})
        if v_loss < best - 1e-4:
            best, stale = v_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
        if epoch % 10 == 0:
            print(f"epoch {epoch}: val_loss={v_loss:.4f} val_acc={v_acc:.3f}")

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "n_in": int(X.shape[1])}, common.CHECKPOINT)
    (common.ARTIFACTS / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=2), encoding="utf-8")
    print(f"Saved {common.CHECKPOINT}. Now run 04_evaluate.py (the test split has not been touched).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
