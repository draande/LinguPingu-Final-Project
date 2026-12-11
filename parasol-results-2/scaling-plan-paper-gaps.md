# Scaling Plan & Paper Gaps Checklist (Post-500/60/300 Update)

With the **500 train / 60 dev / 300 test** run complete on DSMLP (`bfloat16`, `gpu-class=medium`), the biggest statistical and scaling blockers are resolved. This updated checklist tracks what is now done and what high-leverage items remain before submitting the final paper.

## 1. Status Audit: Done vs. Remaining

| Priority | Item | Status | Evidence / Next Action |
|---|---|---|---|
| **P0** | **Scale test set (`n = 300`)** | **DONE** | Eliminated `n = 12` noise (`none` dropped to last at `0.120 F1`); tight 95% CIs (`±0.04`) with statistically significant wins for `sup` and `loo` over `h2o` and `random` at every budget (0.1, 0.3, 0.5) and `sup > tfidf` at 0.5. |
| **P0** | **Scale SUP (500) & LOO (471) training** | **DONE** | `sup/seed0` cleared the Stage 6 TF-IDF gate (`0.478` vs. `0.411` `recall@gold`); `loo/seed0` hit `0.332` `recall@gold` (5.7× random) and matched `sup` on downstream F1 (`0.250` vs. `0.253`). |
| **P0** | **Verify `bfloat16` efficiency (`n = 16`)** | **DONE** | ~66% KV-cache reduction (`21.28 → 7.17–7.19 MB`), 11.9–12.2 ms BERT scoring (faster than SnapKV `15.0 ms`), ~230 ms total query time. |
| **P1 (Highest impact remaining)** | **Test a stronger generator (`Qwen2.5-1.5B-Instruct` or `3B`)** | **TODO** | Even with 100% gold kept at 0.3, `Qwen2.5-0.5B` still got `253/300` wrong on `oracle`, allowing `snapkv` (`3%` all-gold kept) to tie `sup`/`loo` on raw F1 via guessing. Running `Qwen2.5-1.5B-Instruct` on the same 300 test questions (reusing your trained BERT scorers—no retraining needed for `sup`!) will turn your 71% vs. 3% evidence advantage into a clear EM/F1 lead over `snapkv`. |
| **P1** | **Fix Stage 5 LOO checkpoint selection metric** | **TODO** | `05_train_loo.py` still selects checkpoints by noisy full-list Spearman across ~38 zero-delta distractors. Switching selection to `recall@gold` or NDCG@5 should push `loo` closer to `sup` and past the Stage 6 TF-IDF gate (`0.411`). |
| **P2** | **Score-threshold ($\tau$) sweep** | **TODO** | Requested by instructor (parallels KVzap): add `keep = [k for k in spans if score[k] >= tau]` to `07_main_sweep.py` and sweep 4–5 thresholds to plot F1 vs. average context kept. |
| **P2** | **Multi-seed variance (3 scorer seeds)** | **TODO** | Loop `--seed 0 1 2` in `04_train_sup.py` and `05_train_loo.py` (takes ~5 min total on `medium` GPU) to report `mean ± sd` across seeds. |
| **P3** | **Bridge vs. comparison 2×2 split & qualitative cases** | **TODO** | `main_sweep.jsonl` already records `type` (`bridge`/`comparison`)—a ~5-line addition to `09_analyze.py` splits the 2×2 table by question type and pulls 5–10 concrete examples for the paper. |

## 2. Fastest High-Impact Follow-Up: `Qwen2.5-1.5B-Instruct` Eval (~25 min)

Because `sup` is an external BERT encoder trained on HotpotQA supporting facts, you can test `Qwen2.5-1.5B-Instruct` on the **exact same 300 test questions** immediately (comparing `full`, `none`, `random`, `tfidf`, `snapkv`, `h2o`, `sup`, `oracle` — and optionally `loo` trained on 0.5B to test cross-generator transfer!):

```bash
# Inside a -b -S medium GPU pod:
cd ~/private/LinguPingu-Final-Project
source .venv-cu128/bin/activate
export USE_TF=0
export LINGUPINGU_DTYPE=bfloat16

python -u scripts/07_main_sweep.py \
  --n-test 300 --max-new 32 --seed 0 \
  --generator Qwen/Qwen2.5-1.5B-Instruct \
  --out results/main_sweep_15b.jsonl 2>&1 | tee logs/07_main_sweep_15b.log

python -u scripts/09_analyze.py --src results/main_sweep_15b.jsonl 2>&1 | tee logs/09_analyze_15b.log
```

## 3. Paper Writing Checklist (`draft-1.md` → Final Draft)

- [ ] Replace the three `[NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS]` markers in Section 1 using `lit-positioning-draft1-fillins.md`.
- [ ] Update Section 2 & 3 with the final **500 / 60 / 300** split, `bfloat16` precision, and `max_new_tokens=32`.
- [ ] Add the **Results** section with:
  - Stage 6 intrinsic ranking table (`sup` clearing TF-IDF at `0.478` vs. `0.411`; `loo` at `0.332`)
  - Stage 7/9 leaderboard + accuracy-vs-budget chart (`dsmlp-500-results-summary.png`)
  - Paired bootstrap F1 table (`sup`/`loo` beating `h2o` and `random` at all budgets; `sup` beating `tfidf` at `0.5`)
  - Error 2×2 table at 0.3 budget proving `sup` (71%) and `loo` (40%) ground answers in evidence while `snapkv` (3%) and `h2o` (1%) rely on guessing
  - Stage 8 efficiency chart (`dsmlp-500-efficiency-summary.png`) showing ~66% KV reduction (`21.28 → 7.17–7.19 MB`) with `11.9–12.2 ms` scoring overhead
- [ ] Add **Limitations & Discussion** (one-shot head-averaged SnapKV/H2O baselines, `Qwen2.5-0.5B` multi-hop reasoning ceiling, LOO `base_nll > 15` filtering of 29/500 train questions, and post-prefill vs. prefill savings).
