"""Figure step 1. HotpotQA -> fixed splits -> per-sentence records.

Reads : HuggingFace hotpotqa/hotpot_qa (distractor), streamed.
Writes: data/processed/{train,dev,test}.jsonl, results/data_stats.json
Every later stage reads these files, so every method sees identical examples.
"""
import argparse
import json

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from common import GENERATOR, ROOT, build_prompt, normalize, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=300)
ap.add_argument("--n-dev", type=int, default=60)
ap.add_argument("--n-test", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--generator", default=GENERATOR)
args = ap.parse_args()


def stream(split, n):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, streaming=True)
    out = []
    for raw in ds.shuffle(seed=args.seed, buffer_size=2000):
        ex = normalize(raw)
        if any(s["is_gold"] for s in ex["sentences"]):
            out.append(ex)
        if len(out) >= n:
            break
    return out


# HF 'validation' (public labels) is our test set; dev is held out from train.
pool = stream("train", args.n_train + args.n_dev)
splits = {"train": pool[: args.n_train], "dev": pool[args.n_train:], "test": stream("validation", args.n_test)}
for name, rows in splits.items():
    write_jsonl(ROOT / "data" / "processed" / f"{name}.jsonl", rows)

# sanity statistics + the span invariant (every token is pinned or in exactly one sentence)
tok = AutoTokenizer.from_pretrained(args.generator)
sample = splits["test"][:20] or splits["dev"][:20]
lens, n_sent = [], []
for ex in sample:
    p = build_prompt(ex, tok)
    covered = len(p["pinned"]) + sum(len(v) for v in p["spans"].values())
    assert covered == p["n"], "token partition broken"
    assert all(p["spans"][k] for k in p["spans"]), "empty sentence span"
    lens.append(p["n"])
    n_sent.append(len(ex["sentences"]))

stats = {
    "sizes": {k: len(v) for k, v in splits.items()},
    "sentences_per_example": {"mean": float(np.mean(n_sent)), "min": int(min(n_sent)), "max": int(max(n_sent))},
    "prompt_tokens": {"mean": float(np.mean(lens)), "min": int(min(lens)), "max": int(max(lens))},
    "gold_per_example": float(np.mean([sum(s["is_gold"] for s in ex["sentences"]) for ex in pool])),
    "types": {t: sum(ex["type"] == t for ex in pool) for t in ("bridge", "comparison")},
}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
