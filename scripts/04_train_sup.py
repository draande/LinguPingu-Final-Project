"""Figure step 4. Train the BERT-style encoder on supporting-fact labels (SUP).

Answer key: 1 if HotpotQA lists the sentence as a supporting fact, else 0.
Loss      : binary cross-entropy, positives up-weighted (gold sentences are rare).
Reads : data/processed/{train,dev}.jsonl
Writes: checkpoints/sup/seed<k>.pt (best dev AUPRC), results/train_sup_seed<k>.json
Qwen is not involved. Use --limit N to train on the same N examples as the LOO scorer (size-matched run).
"""
import argparse
import json

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from common import (ROOT, SCORER_BASE, SentenceScorer, encode_pairs, eval_scorer, get_device, pair_inputs,
                    read_jsonl, save_scorer, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=SCORER_BASE)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="use only the first N train examples (0 = all)")
ap.add_argument("--patience", type=int, default=2)
args = ap.parse_args()

device = get_device()
set_seed(args.seed)
train = read_jsonl(ROOT / "data" / "processed" / "train.jsonl")
train = train[: args.limit] if args.limit else train
dev = read_jsonl(ROOT / "data" / "processed" / "dev.jsonl")
tok = AutoTokenizer.from_pretrained(args.base)
model = SentenceScorer(args.base).to(device)

# one training item per (question, sentence) pair
Q, S, Y = [], [], []
for ex in train:
    q, s = pair_inputs(ex)
    Q += q
    S += s
    Y += [float(x["is_gold"]) for x in ex["sentences"]]
Y = torch.tensor(Y)
pos_weight = ((len(Y) - Y.sum()) / Y.sum()).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

out_path = ROOT / "checkpoints" / "sup" / f"seed{args.seed}.pt"
best, bad, hist = -1.0, 0, []
for epoch in range(args.epochs):
    model.train()
    perm, total = torch.randperm(len(Y)), 0.0
    for i in range(0, len(perm), args.bs):
        idx = perm[i:i + args.bs].tolist()
        z = model(**encode_pairs(tok, [Q[j] for j in idx], [S[j] for j in idx], device))
        loss = F.binary_cross_entropy_with_logits(z.float(), Y[idx].to(device), pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    m = eval_scorer(model, tok, dev, device)                      # dev quality after each epoch
    hist.append({"epoch": epoch, "train_loss": total / len(Y), **m})
    print(f"[sup] epoch {epoch} loss {total/len(Y):.4f} | dev AUPRC {m['auprc']:.3f}  recall@gold {m['recall_at_gold']:.3f}")
    if m["auprc"] > best:                                         # keep the best checkpoint
        best, bad = m["auprc"], 0
        save_scorer(model, args.base, out_path)
    else:
        bad += 1
        if bad >= args.patience:
            break
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"train_sup_seed{args.seed}.json").write_text(json.dumps({"args": vars(args), "history": hist}, indent=1))
print("saved", out_path)
