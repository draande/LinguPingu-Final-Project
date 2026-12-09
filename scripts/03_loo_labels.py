"""Figure step 3. Leave-one-out answer key from frozen Qwen.

delta[k] = NLL(gold answer | context without sentence k) - NLL(gold answer | full context)
Large positive delta = removing that sentence made the gold answer much less likely.

Reads : data/processed/{train,dev}.jsonl, the same prompt builder the sweep uses
Writes: data/loo_labels/{train,dev}.jsonl  ({id, base_nll, delta:[...]}), results/loo_label_stats.json
Slow step: about (N+1) Qwen passes per example. Resumable: examples already written are skipped.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import (GENERATOR, ROOT, append_jsonl, build_prompt, load_generator, read_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=40)
ap.add_argument("--n-dev", type=int, default=15)
ap.add_argument("--chunk", type=int, default=8)
ap.add_argument("--nll-max", type=float, default=15.0, help="skip if Qwen cannot produce the answer at all")
ap.add_argument("--generator", default=GENERATOR)
args = ap.parse_args()

model, tok, device = load_generator(args.generator)


@torch.inference_mode()
def answer_nll(prompts, answer_ids):
    """Teacher-forced NLL (summed over answer tokens) of the gold answer for each prompt.
    Left-padded so the answer tokens are the last positions of every row."""
    A, out = len(answer_ids), []
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ans = torch.tensor(answer_ids, device=device)
    for i in range(0, len(prompts), args.chunk):
        seqs = [p + answer_ids for p in prompts[i:i + args.chunk]]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, L - len(s):] = torch.tensor(s)
            mask[r, L - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), position_ids=pos.to(device),
                       logits_to_keep=A + 1).logits[:, :A].float()
        lp = F.log_softmax(logits, -1).gather(-1, ans.expand(len(seqs), A).unsqueeze(-1)).squeeze(-1)
        out += (-lp.sum(-1)).tolist()
    return out


stats = {}
for split, n in (("train", args.n_train), ("dev", args.n_dev)):
    path = ROOT / "data" / "loo_labels" / f"{split}.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    examples = read_jsonl(ROOT / "data" / "processed" / f"{split}.jsonl")[:n]
    skipped = 0
    for i, ex in enumerate(examples):
        if ex["id"] in done:
            continue
        answer_ids = tok(ex["answer"], add_special_tokens=False).input_ids
        prompts = [build_prompt(ex, tok)["ids"]] + [build_prompt(ex, tok, drop={s["k"]})["ids"] for s in ex["sentences"]]
        nll = answer_nll(prompts, answer_ids)
        base, delta = nll[0], [x - nll[0] for x in nll[1:]]
        if base > args.nll_max or np.std(delta) < 1e-3:
            skipped += 1
            continue
        append_jsonl(path, [{"id": ex["id"], "base_nll": base, "delta": delta}])
        print(f"[{split} {i+1}/{len(examples)}] base_nll={base:.2f} max_delta={max(delta):.2f}", flush=True)
    rows = read_jsonl(path)
    by_id = {ex["id"]: ex for ex in read_jsonl(ROOT / "data" / "processed" / f"{split}.jsonl")}
    gold_d, other_d, top_is_gold = [], [], []
    for r in rows:
        sents = by_id[r["id"]]["sentences"]
        for s, d in zip(sents, r["delta"]):
            (gold_d if s["is_gold"] else other_d).append(d)
        top_is_gold.append(sents[int(np.argmax(r["delta"]))]["is_gold"])
    stats[split] = {"labelled": len(rows), "skipped_this_run": skipped,
                    "mean_delta_gold": float(np.mean(gold_d)) if gold_d else None,
                    "mean_delta_non_gold": float(np.mean(other_d)) if other_d else None,
                    "top_delta_sentence_is_gold": float(np.mean(top_is_gold)) if top_is_gold else None}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "loo_label_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
