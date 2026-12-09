"""Figure step 9. Turn the sweep log into the comparison tables and plots.

Reads : results/main_sweep.jsonl (and results/profile.json if present)
Writes: results/summary.md, results/figures/accuracy_vs_budget.png
  1. per method x budget: EM, F1 with 95% bootstrap CI, evidence kept, cache size
  2. paired bootstrap on per-question F1: SUP vs LOO, and each scorer vs SnapKV / H2O / random
  3. error 2x2: all gold sentences kept? x answer correct?  (scorer failure vs Qwen failure)
"""
import argparse
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT, bootstrap_ci, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "results" / "main_sweep.jsonl"))
args = ap.parse_args()

rows = read_jsonl(args.src)
assert rows, "no sweep rows: run 07_main_sweep.py first"
groups = defaultdict(list)
for r in rows:
    groups[(r["method"], r["budget"])].append(r)
ORDER = ["none", "random", "tfidf", "snapkv", "h2o", "sup", "loo", "oracle", "full"]
keys = sorted(groups, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, k[1]))
mean = lambda g, f: float(np.mean([r[f] for r in g]))

out = ["# Sweep summary (trial-scale numbers; see caveats)", "",
       "| method | budget | n | EM [95% CI] | F1 [95% CI] | gold sentences kept | all gold kept | context kept | KV MB |",
       "|---|---|---|---|---|---|---|---|---|"]
for k in keys:
    g = groups[k]
    em, f1 = [r["em"] for r in g], [r["f1"] for r in g]
    (el, eh), (fl, fh) = bootstrap_ci(em), bootstrap_ci(f1)
    ctx = np.mean([r["ctx_kept"] / max(1, r["ctx_total"]) for r in g])
    out.append(f"| {k[0]} | {k[1]:.1f} | {len(g)} | {np.mean(em):.2f} [{el:.2f},{eh:.2f}] | {np.mean(f1):.2f} [{fl:.2f},{fh:.2f}] | "
               f"{mean(g, 'gold_sent_recall'):.2f} | {mean(g, 'all_gold_kept'):.2f} | {ctx:.2f} | {mean(g, 'kv_bytes')/1e6:.1f} |")


def paired(a, b, budget, field="f1", n=2000):
    ga = {r["id"]: r[field] for r in groups.get((a, budget), [])}
    gb = {r["id"]: r[field] for r in groups.get((b, budget), [])}
    ids = sorted(set(ga) & set(gb))
    if len(ids) < 5:
        return None
    d = np.array([ga[i] - gb[i] for i in ids])
    rng = np.random.default_rng(0)
    bs = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(ids)


budgets = sorted({k[1] for k in groups if k[0] not in ("full", "none")})
out += ["", "## Paired differences in F1 (A minus B, same questions; interval covering 0 = not a clear difference)", "",
        "| A vs B | budget | mean diff | 95% CI | n |", "|---|---|---|---|---|"]
for a, b in [("sup", "loo"), ("sup", "snapkv"), ("loo", "snapkv"), ("sup", "h2o"), ("loo", "h2o"),
             ("sup", "tfidf"), ("loo", "tfidf"), ("sup", "random"), ("loo", "random")]:
    for bud in budgets:
        p = paired(a, b, bud)
        if p:
            out.append(f"| {a} vs {b} | {bud:.1f} | {p[0]:+.3f} | [{p[1]:+.3f}, {p[2]:+.3f}] | {p[3]} |")

out += ["", "## Error 2x2: all gold kept? x correct (EM)", "",
        "| method | budget | kept & correct | kept & wrong (Qwen failed to combine) | dropped & correct (guess/memory) | dropped & wrong (selection failure) |",
        "|---|---|---|---|---|---|"]
for k in keys:
    if k[0] in ("full", "none"):
        continue
    g = groups[k]
    c = lambda kept, ok: sum((r["all_gold_kept"] == kept) and (r["em"] == ok) for r in g)
    out.append(f"| {k[0]} | {k[1]:.1f} | {c(1.0, 1.0)} | {c(1.0, 0.0)} | {c(0.0, 1.0)} | {c(0.0, 0.0)} |")

(ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m in ORDER:
    pts = sorted((k[1], mean(groups[k], "f1")) for k in groups if k[0] == m and m not in ("full", "none"))
    if pts:
        ax.plot(*zip(*pts), marker="o", label=m)
for m, ls in (("full", "--"), ("none", ":")):
    if (m, 1.0 if m == "full" else 0.0) in groups:
        ax.axhline(mean(groups[(m, 1.0 if m == "full" else 0.0)], "f1"), ls=ls, color="gray", label=f"{m} (reference)")
ax.set_xlabel("context budget kept (fraction of context tokens)")
ax.set_ylabel("F1")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(ROOT / "results" / "figures" / "accuracy_vs_budget.png", dpi=150)
out += ["", "![accuracy vs budget](figures/accuracy_vs_budget.png)"]
(ROOT / "results" / "summary.md").write_text("\n".join(out))
print("\n".join(out))
