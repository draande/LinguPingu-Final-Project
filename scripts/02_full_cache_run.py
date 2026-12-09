"""Figure step 2. Frozen Qwen reads the full prompt and answers (ceiling), and with no context (floor).

Reads : data/processed/<split>.jsonl
Writes: results/dev_full.json
Purpose: confirm Qwen can do the task, check the answer extraction, time prefill vs decode.
If full-cache EM/F1 is near zero, fix the prompt in common.py before running later stages.
"""
import argparse
import json
import time

import numpy as np
import torch

from common import (GENERATOR, ROOT, build_prompt, clean_answer, decode, exact_match, f1_score,
                    load_generator, prefill, prune_cache, read_jsonl, sync)

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--max-new", type=int, default=16)
ap.add_argument("--generator", default=GENERATOR)
args = ap.parse_args()

model, tok, device = load_generator(args.generator)
eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
          else [model.generation_config.eos_token_id])
examples = read_jsonl(ROOT / "data" / "processed" / f"{args.split}.jsonl")[: args.n]


def answer(ex, context):
    prompt = build_prompt(ex, tok, context=context)
    ids = torch.tensor([prompt["ids"]], device=device)
    sync(device); t0 = time.perf_counter()
    out = prefill(model, ids)
    sync(device); t1 = time.perf_counter()
    cache = prune_cache(out.past_key_values, torch.arange(prompt["n"], device=device))   # keep everything
    toks = decode(model, eos, out.logits[0, -1], cache, prompt["n"], args.max_new, device)
    sync(device); t2 = time.perf_counter()
    return clean_answer(tok.decode(toks)), t1 - t0, t2 - t1, prompt["n"]


res = {"full": [], "none": []}
for i, ex in enumerate(examples):
    for name, ctx in (("full", True), ("none", False)):
        pred, tp, td, n = answer(ex, ctx)
        res[name].append({"id": ex["id"], "pred": pred, "gold": ex["answer"], "em": exact_match(pred, ex["answer"]),
                          "f1": f1_score(pred, ex["answer"]), "t_prefill": tp, "t_decode": td, "tokens": n})
    if i < 5:
        print(f"Q: {ex['question']}\n   gold={ex['answer']!r}  full={res['full'][-1]['pred']!r}  none={res['none'][-1]['pred']!r}")

summary = {k: {"n": len(v), "EM": float(np.mean([r["em"] for r in v])), "F1": float(np.mean([r["f1"] for r in v])),
               "prefill_s": float(np.mean([r["t_prefill"] for r in v])), "decode_s": float(np.mean([r["t_decode"] for r in v])),
               "prompt_tokens": float(np.mean([r["tokens"] for r in v]))} for k, v in res.items()}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "dev_full.json").write_text(json.dumps({"summary": summary, "rows": res}, indent=1))
print(json.dumps(summary, indent=2))
if summary["full"]["EM"] < 0.05:
    print("WARNING: full-cache EM is near zero. Check the prompt / answer extraction before continuing.")
