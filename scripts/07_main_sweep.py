"""Figure step 7. Nine cache setups, same Qwen, same questions, same budgets -> answers.

For each test example: Qwen reads the full prompt ONCE (prefill). Then each method picks a keep-set of
token positions, the rest are deleted from the cache, and Qwen decodes the answer (greedy, original
position ids). One row per (example, method, budget).

Methods (all pick a keep-set under the same token budget):
  full    keep everything (budget 1.0)          none    instruction+question only, re-prefilled (budget 0)
  random  random sentences                      oracle  gold sentences first, then random fill
  tfidf   word overlap with the question        snapkv  tokens the question attends to (one-shot)
  h2o     heavily attended + recent tokens      sup/loo trained encoders' top-scoring sentences

Reads : data/processed/test.jsonl, checkpoints/{sup,loo}/seed0.pt (if present)
Writes: results/main_sweep.jsonl (resumable: finished rows are skipped)
"""
import argparse
import time

import torch

from common import (GENERATOR, ROOT, append_jsonl, build_prompt, cache_bytes, clean_answer, decode, exact_match,
                    f1_score, h2o_keep, load_generator, load_scorer, oracle_scores, prefill, prune_cache,
                    random_scores, read_jsonl, retention_stats, score_example, select_sentences, snapkv_keep,
                    sync, tfidf_scores)

ap = argparse.ArgumentParser()
ap.add_argument("--n-test", type=int, default=30)
ap.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.3, 0.5])
ap.add_argument("--methods", nargs="+", default=["full", "none", "random", "oracle", "tfidf", "snapkv", "h2o", "sup", "loo"])
ap.add_argument("--max-new", type=int, default=16)
ap.add_argument("--seed", type=int, default=0, help="which scorer checkpoint (seed<k>.pt) and random-baseline seed")
ap.add_argument("--generator", default=GENERATOR)
ap.add_argument("--out", default=str(ROOT / "results" / "main_sweep.jsonl"))
args = ap.parse_args()

model, tok, device = load_generator(args.generator)
gc = model.generation_config.eos_token_id
eos = set(gc if isinstance(gc, list) else [gc])
scorers = {}
for kind in ("sup", "loo"):
    ckpt = ROOT / "checkpoints" / kind / f"seed{args.seed}.pt"
    if kind in args.methods and ckpt.exists():
        scorers[kind] = load_scorer(ckpt, device)
methods = [m for m in args.methods if m in ("full", "none", "random", "oracle", "tfidf", "snapkv", "h2o") or m in scorers]
print("methods:", methods)

done = {(r["id"], r["method"], r["budget"]) for r in read_jsonl(args.out)}
need_attn = any(m in methods for m in ("snapkv", "h2o"))
examples = read_jsonl(ROOT / "data" / "processed" / "test.jsonl")[: args.n_test]


def keep_for(method, ex, prompt, budget, attn):
    """The keep-set of token positions for one method. Sentence methods rank sentences; token methods use attention."""
    if method == "random":
        return select_sentences(random_scores(ex, args.seed), prompt, budget)
    if method == "oracle":
        return select_sentences(oracle_scores(ex, args.seed), prompt, budget)
    if method == "tfidf":
        return select_sentences(tfidf_scores(ex), prompt, budget)
    if method in scorers:
        m, stok = scorers[method]
        return select_sentences(score_example(m, stok, ex, device), prompt, budget)
    if method == "snapkv":
        return snapkv_keep(attn, prompt, budget)
    if method == "h2o":
        return h2o_keep(attn, prompt, budget)
    raise ValueError(method)


def answer_from_cache(out, keep, T):
    keep_t = torch.tensor(keep, device=device)
    sync(device); t0 = time.perf_counter()
    cache = prune_cache(out.past_key_values, keep_t)                     # delete every other slot
    sync(device); t1 = time.perf_counter()
    kv = cache_bytes(cache)
    toks = decode(model, eos, out.logits[0, -1], cache, T, args.max_new, device)   # original positions
    sync(device); t2 = time.perf_counter()
    return clean_answer(tok.decode(toks)), kv, t1 - t0, t2 - t1


for i, ex in enumerate(examples):
    plan = [(m, b) for m in methods for b in ({"full": [1.0], "none": [0.0]}.get(m, args.budgets))
            if (ex["id"], m, b) not in done]
    if not plan:
        continue
    prompt = build_prompt(ex, tok)
    T, ids = prompt["n"], torch.tensor([prompt["ids"]], device=device)
    sync(device); t0 = time.perf_counter()
    out = prefill(model, ids, attentions=need_attn)
    sync(device); t_prefill = time.perf_counter() - t0
    rows = []
    for method, budget in plan:
        if method == "none":                                             # true no-context: context never read
            p0 = build_prompt(ex, tok, context=False)
            o = prefill(model, torch.tensor([p0["ids"]], device=device))
            keep, tp, t_score = list(range(p0["n"])), 0.0, 0.0
            pred, kv, t_evict, t_decode = answer_from_cache(o, keep, p0["n"])
            stats = retention_stats(ex, prompt, [])
        else:
            sync(device); ts = time.perf_counter()
            keep = list(range(T)) if method == "full" else keep_for(method, ex, prompt, budget, out.attentions if need_attn else None)
            sync(device); t_score = time.perf_counter() - ts
            pred, kv, t_evict, t_decode = answer_from_cache(out, keep, T)
            stats = retention_stats(ex, prompt, keep)
        rows.append({"id": ex["id"], "type": ex["type"], "method": method, "budget": budget, "pred": pred,
                     "gold": ex["answer"], "em": exact_match(pred, ex["answer"]), "f1": f1_score(pred, ex["answer"]),
                     "kv_bytes": kv, "n_keep": len(keep), "prompt_tokens": T, "t_prefill": t_prefill,
                     "t_score": t_score, "t_evict": t_evict, "t_decode": t_decode, **stats})
    append_jsonl(args.out, rows)
    del out
    print(f"[{i+1}/{len(examples)}] {ex['id'][:8]} gold={ex['answer']!r} -> " +
          ", ".join(f"{r['method']}@{r['budget']}={r['pred'][:14]!r}" for r in rows[:4]) + " ...", flush=True)
print("wrote", args.out)
