# Script workflow (mock-up)

Which script runs when, what it reads and writes, and which `src/linguping/` modules it calls.
This is a **design mock-up**: none of these scripts exist yet. Names follow [`../PROJECT_PLAN.md`](../PROJECT_PLAN.md) §7 and the pseudocode in [`encoder_pseudocode.md`](encoder_pseudocode.md).

Rule: every script takes `--config` and `--seed`, and writes its config and git hash next to its outputs.

---

## 1. Dependency flow

```
 00_prepare_data ──► data/processed, splits/
        │
        ├──────────────► 01_run_full_cache ──► prompt_v1.txt, dev EM/F1 (sanity + prompt tuning)
        │
        ├──► 02_make_loo_labels ──► data/loo_labels/*.parquet   (slow: N+1 Qwen passes/example)
        │                                  │
        ├──► 03_train_sup ─────────────────┼──► checkpoints/sup/seed{0,1,2}.pt
        │                                  ▼
        │                           04_train_loo ──► checkpoints/loo/seed{0,1,2}.pt
        │                                  │
        │          05_eval_scorers ◄───────┴── (both checkpoint sets)  ──► results/scorer_intrinsic.csv
        │
        └──► 06_run_sweep ◄── checkpoints + baselines ──► results/main_sweep.parquet
                   │
                   ├──► 07_profile ──► results/profile.csv
                   └──► 08_analyze ──► results/figures/, tables, error 2×2
```

Runs that can go in parallel: `01`, `02` and `03` all depend only on `00`. `04` waits for `02`. `06` waits for `03` and `04` (the baseline-only part of `06` can start earlier).

---

## 2. Scripts and their roles

| # | Script | Role | Reads | Writes | Calls (`src/linguping/…`) | Owner |
|---|---|---|---|---|---|---|
| 00 | `00_prepare_data.py` | Load HotpotQA, make seeded splits, segment sentences, build the sentence→Qwen-token-span map | HF `hotpot_qa` | `data/processed/`, `data/splits/*.json` | `data.hotpot`, `data.segment`, `data.splits` | Faizan |
| 01 | `01_run_full_cache.py` | Full-cache and no-context runs on dev. Tune the short-answer prompt. Time one example for the compute estimates | `data/processed`, `configs/generator.yaml` | `prompt_v1.txt`, `results/dev_full.json` | `data.prompt`, `cache.generate`, `eval.metrics` | Dax / Harvir |
| 02 | `02_make_loo_labels.py` | Compute Δᵢ = NLL(a∣q,C∖sᵢ) − NLL(a∣q,C) with frozen Qwen. Cache to disk. Resumable | `data/processed`, `splits/` | `data/loo_labels/*.parquet` | `scorers.make_al_labels`, `data.prompt` | Pooja |
| 03 | `03_train_sup.py` | Train the encoder on gold supporting-fact labels (BCE). Early-stop on dev AUPRC | `data/processed`, `scorer_sf.yaml` | `checkpoints/sup/`, `runs/sup/*.json` | `scorers.encoder`, `scorers.train_sf` | Hemendra |
| 04 | `04_train_loo.py` | Same encoder trained on LOO Δ labels. `--loss {listnet,mse,pairwise}` | `data/loo_labels`, `scorer_al.yaml` | `checkpoints/loo/`, `runs/loo/*.json` | `scorers.encoder`, `scorers.train_al` | Pooja |
| 05 | `05_eval_scorers.py` | Intrinsic scorer quality: AUPRC, Recall@gold, both-hops-in-top-k. No Qwen needed | checkpoints, `splits/` | `results/scorer_intrinsic.csv` | `scorers.encoder`, `eval.metrics` | Hemendra / Pooja |
| 06 | `06_run_sweep.py` | Main experiment: every method × budget × test id. Resumable, logs a row per cell | everything above, `eval.yaml` | `results/main_sweep.parquet` | `cache.generate`, `cache.select`, `cache.evict`, `baselines.*` | Harvir / Revant |
| 07 | `07_profile.py` | Timing and memory: prefill, score, evict, decode, KV bytes, peak GPU memory. Warm-up discarded | checkpoints, test ids | `results/profile.csv` | `eval.profile`, `cache.generate` | Harvir |
| 08 | `08_analyze.py` | Bootstrap CIs, paired tests, seeds mean±sd, figures, error 2×2 | `main_sweep.parquet`, `profile.csv` | `results/figures/`, `results/tables/` | `eval.stats`, `eval.metrics` | Harvir / Dax |

Support (not run directly): `src/linguping/utils/` for seeds, logging, io. `tests/` for `test_evict.py`, `test_segment.py`, `test_metrics.py`. `notebooks/00_walkthrough.ipynb` for the annotated demo (graded).

---

## 3. What happens inside `06_run_sweep.py`

```
for policy in [Full, NoContext, Random, Oracle, TfIdf, SnapKV, H2O, SUP, LOO]:
  for budget in [0, .1, .2, .3, .5, 1.0]:
    for ex in test_ids:
      if row_exists(policy, budget, ex.id): continue        # resume after a crash
      prompt = data.prompt.build(ex)                        # ids, spans, pinned tokens
      out    = generate.prefill(G, prompt)                  # timed
      keep   = policy.keep_set(ex, prompt, budget)          # SUP/LOO: encoder scores once; SnapKV/H2O: use out.attn
      cache  = evict(out.past, keep)                        # timed
      ans    = generate.decode(G, cache, start_pos=len(prompt.ids))   # timed
      append_row(ex.id, policy, budget, keep, ans, timings, kv_bytes)
```

---

## 4. Mock run order (copy-paste)

```bash
# one-time setup
pip install -r requirements.txt
pytest tests/                                   # evict/segment/metrics invariants must pass first

# stage 0: data + sanity
python scripts/00_prepare_data.py   --config configs/data.yaml      --seed 0
python scripts/01_run_full_cache.py --config configs/generator.yaml --split dev

# stage 1: labels and scorers (02 and 03 in parallel)
python scripts/02_make_loo_labels.py --config configs/scorer_al.yaml --n-train 3000 &
for s in 0 1 2; do python scripts/03_train_sup.py --config configs/scorer_sf.yaml --seed $s; done
wait
for s in 0 1 2; do python scripts/04_train_loo.py --config configs/scorer_al.yaml --loss listnet --seed $s; done
python scripts/05_eval_scorers.py --config configs/eval.yaml

# stage 2: main experiment + cost
python scripts/06_run_sweep.py --config configs/eval.yaml --n-test 1000
python scripts/07_profile.py   --config configs/eval.yaml

# stage 3: analysis and paper artifacts
python scripts/08_analyze.py   --config configs/eval.yaml
```

Fast path for a first end-to-end check: add `--n-train 50 --n-test 20 --seed 0` to every command and confirm that `results/figures/` fills in before launching real runs.

---

## 5. Run-time gates (what must be true before moving on)

| After | Check | If it fails |
|---|---|---|
| `pytest` | keep-all cache gives identical logits to full cache; positions preserved | fix `evict.py` before anything else |
| `00` | no token belongs to two sentences; span sums match prompt length | fix `segment.py` (newline separator) |
| `01` | full-cache EM/F1 on dev is plausible (not near 0) | fix prompt or answer extraction |
| `02` | Δ has variance per example; ≥ ~60% of examples kept after filtering | check answer formatting and NLL cap |
| `03` / `04` | dev metric improves over epochs and beats TF-IDF | check pos_weight / learning rate |
| `05` | SUP and LOO both beat random on Recall@gold | do not run `06` with a broken scorer |
| `06` | Full at B=100% equals the `01` full-cache result | harness bug |
