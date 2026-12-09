"""Figure step 6. Is each scorer any good on its own, before spending Qwen time on the sweep?

For every trained checkpoint (and the random / TF-IDF / oracle references), score each test example's
sentences and measure how well the gold evidence is ranked. No Qwen involved.
  recall@gold      : share of gold sentences inside the top-|gold| scores
  all_gold_in_top5 : 1 if every gold sentence is in the top 5
  auprc            : ranking quality over all sentences
Reads : checkpoints/{sup,loo}/*.pt, data/processed/test.jsonl
Writes: results/scorer_intrinsic.json
Gate  : both learned scorers should beat random and TF-IDF on recall@gold (--strict makes it an error).
"""
import argparse
import json
import sys

from common import (ROOT, get_device, load_scorer, oracle_scores, random_scores, rank_metrics, read_jsonl,
                    score_example, tfidf_scores)

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--strict", action="store_true")
args = ap.parse_args()

device = get_device()
examples = read_jsonl(ROOT / "data" / "processed" / f"{args.split}.jsonl")
results = {
    "random": rank_metrics(examples, [random_scores(e) for e in examples]),
    "tfidf": rank_metrics(examples, [tfidf_scores(e) for e in examples]),
    "oracle": rank_metrics(examples, [oracle_scores(e) for e in examples]),
}
for kind in ("sup", "loo"):
    for ckpt in sorted((ROOT / "checkpoints" / kind).glob("seed*.pt")):
        model, tok = load_scorer(ckpt, device)
        results[f"{kind}/{ckpt.stem}"] = rank_metrics(examples, [score_example(model, tok, e, device) for e in examples])

print(f"{'scorer':<14}{'recall@gold':>12}{'gold in top5':>14}{'AUPRC':>9}")
for name, m in results.items():
    print(f"{name:<14}{m['recall_at_gold']:>12.3f}{m['all_gold_in_top5']:>14.3f}{m['auprc']:>9.3f}")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "scorer_intrinsic.json").write_text(json.dumps({"split": args.split, "n": len(examples), "results": results}, indent=1))

floor = max(results["random"]["recall_at_gold"], results["tfidf"]["recall_at_gold"])
weak = [k for k, m in results.items() if "/" in k and m["recall_at_gold"] <= floor]
if weak:
    print(f"GATE: {weak} do not beat both random and TF-IDF on recall@gold ({floor:.3f}).")
    if args.strict:
        sys.exit(1)
else:
    print("GATE: all learned scorers beat random and TF-IDF.")
