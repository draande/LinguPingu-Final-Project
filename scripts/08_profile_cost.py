"""Figure step 8. What does each method cost? (time per stage and cache size)

Run separately from the sweep so the GPU is warmed up and every stage is synchronised before timing.
Stages: prefill (Qwen reads the prompt), score+select (choose what to keep), evict (prune cache), decode.
SnapKV needs the model's attention weights, so its prefill is timed with output_attentions=True; this is
slower and uses more memory than normal attention, so its time is not a like-for-like comparison.
Reads : data/processed/test.jsonl, checkpoints
Writes: results/profile.json
Note  : peak GPU memory is not reported here (Apple GPUs expose no peak counter); cache size is exact.
"""
import argparse
import json
import statistics as st
import time

import torch

from common import (GENERATOR, ROOT, build_prompt, cache_bytes, decode, load_generator, load_scorer, prefill,
                    prune_cache, read_jsonl, score_example, select_sentences, snapkv_keep, sync, tfidf_scores)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--budget", type=float, default=0.3)
ap.add_argument("--max-new", type=int, default=16)
ap.add_argument("--generator", default=GENERATOR)
args = ap.parse_args()

model, tok, device = load_generator(args.generator)
gc = model.generation_config.eos_token_id
eos = set(gc if isinstance(gc, list) else [gc])
scorers = {k: load_scorer(ROOT / "checkpoints" / k / "seed0.pt", device) for k in ("sup", "loo")
           if (ROOT / "checkpoints" / k / "seed0.pt").exists()}
methods = ["full", "tfidf", "snapkv"] + list(scorers)
examples = read_jsonl(ROOT / "data" / "processed" / "test.jsonl")[: args.n + args.warmup]


def timed(fn):
    sync(device); t = time.perf_counter()
    r = fn()
    sync(device)
    return r, time.perf_counter() - t


rows = {m: [] for m in methods}
for i, ex in enumerate(examples):
    prompt = build_prompt(ex, tok)
    T, ids = prompt["n"], torch.tensor([prompt["ids"]], device=device)
    for m in methods:
        out, t_prefill = timed(lambda: prefill(model, ids, attentions=(m == "snapkv")))
        if m == "full":
            keep, t_score = list(range(T)), 0.0
        elif m == "tfidf":
            keep, t_score = timed(lambda: select_sentences(tfidf_scores(ex), prompt, args.budget))
        elif m == "snapkv":
            keep, t_score = timed(lambda: snapkv_keep(out.attentions, prompt, args.budget))
        else:
            sm, stok = scorers[m]
            keep, t_score = timed(lambda: select_sentences(score_example(sm, stok, ex, device), prompt, args.budget))
        cache, t_evict = timed(lambda: prune_cache(out.past_key_values, torch.tensor(keep, device=device)))
        kv = cache_bytes(cache)
        _, t_decode = timed(lambda: decode(model, eos, out.logits[0, -1], cache, T, args.max_new, device))
        if i >= args.warmup:                                           # discard warm-up examples
            rows[m].append({"prefill": t_prefill, "score_select": t_score, "evict": t_evict, "decode": t_decode, "kv_bytes": kv})

summary = {m: {k: st.median(r[k] for r in v) for k in v[0]} for m, v in rows.items() if v}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "profile.json").write_text(json.dumps({"budget": args.budget, "n": args.n, "median": summary}, indent=1))
print(f"median over {args.n} examples, budget {args.budget}")
print(f"{'method':<8}{'prefill s':>10}{'score s':>9}{'evict s':>9}{'decode s':>10}{'KV MB':>8}")
for m, v in summary.items():
    print(f"{m:<8}{v['prefill']:>10.3f}{v['score_select']:>9.4f}{v['evict']:>9.4f}{v['decode']:>10.3f}{v['kv_bytes']/1e6:>8.2f}")
