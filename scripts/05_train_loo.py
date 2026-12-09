"""Figure step 5. Train the SAME encoder on the LOO answer key (delta from step 3).

Answer key: delta per sentence (how much Qwen's answer got worse without it), graded not yes/no.
Loss      : ListNet by default: cross-entropy between softmax(delta/T) and softmax(z) over one
            example's sentences. --loss mse regresses z-scored delta instead.
Reads : data/processed/{train,dev}.jsonl, data/loo_labels/{train,dev}.jsonl
Writes: checkpoints/loo/seed<k>.pt (best dev Spearman vs delta), results/train_loo_seed<k>.json
Delta is only a training target here. At test time the scorer predicts z from question+sentence alone.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from common import (ROOT, SCORER_BASE, SentenceScorer, encode_pairs, eval_scorer, get_device, pair_inputs,
                    read_jsonl, save_scorer, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=SCORER_BASE)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--ex-per-step", type=int, default=4, help="examples whose gradients are summed per update")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--loss", choices=["listnet", "mse"], default="listnet")
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--patience", type=int, default=3)
args = ap.parse_args()

device = get_device()
set_seed(args.seed)
labels = {s: {r["id"]: r["delta"] for r in read_jsonl(ROOT / "data" / "loo_labels" / f"{s}.jsonl")} for s in ("train", "dev")}
train = [e for e in read_jsonl(ROOT / "data" / "processed" / "train.jsonl") if e["id"] in labels["train"]]
dev = [e for e in read_jsonl(ROOT / "data" / "processed" / "dev.jsonl") if e["id"] in labels["dev"]]
assert train and dev, "run 03_loo_labels.py first (need labelled train and dev examples)"
print(f"[loo] {len(train)} labelled train examples, {len(dev)} labelled dev examples")

tok = AutoTokenizer.from_pretrained(args.base)
model = SentenceScorer(args.base).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

out_path = ROOT / "checkpoints" / "loo" / f"seed{args.seed}.pt"
best, bad, hist = -9.0, 0, []
for epoch in range(args.epochs):
    model.train()
    total = 0.0
    opt.zero_grad()
    for n, i in enumerate(np.random.permutation(len(train)), 1):   # one example = all its sentences
        ex = train[i]
        q, s = pair_inputs(ex)
        z = model(**encode_pairs(tok, q, s, device)).float()
        d = torch.tensor(labels["train"][ex["id"]], device=device)
        if args.loss == "listnet":
            loss = -(F.softmax(d / args.temp, -1) * F.log_softmax(z, -1)).sum()
        else:
            loss = F.mse_loss(z, (d - d.mean()) / (d.std() + 1e-6))
        (loss / args.ex_per_step).backward()
        total += loss.item()
        if n % args.ex_per_step == 0 or n == len(train):
            opt.step()
            opt.zero_grad()
    m = eval_scorer(model, tok, dev, device, labels["dev"])
    hist.append({"epoch": epoch, "train_loss": total / len(train), **m})
    rho = m["spearman_vs_delta"] if m["spearman_vs_delta"] is not None else -9.0
    print(f"[loo/{args.loss}] epoch {epoch} loss {total/len(train):.4f} | dev Spearman {rho:.3f}  recall@gold {m['recall_at_gold']:.3f}")
    if rho > best:
        best, bad = rho, 0
        save_scorer(model, args.base, out_path)
    else:
        bad += 1
        if bad >= args.patience:
            break
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"train_loo_seed{args.seed}.json").write_text(json.dumps({"args": vars(args), "history": hist}, indent=1))
print("saved", out_path)
