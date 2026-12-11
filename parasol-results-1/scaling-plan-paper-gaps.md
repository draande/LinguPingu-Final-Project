# Scaling Plan & Paper Gaps Checklist

Now that the full 9-stage pipeline runs fast on DSMLP (`launch-sp26-cuda128.sh` + `-l gpu-class=medium`), this checklist prioritizes what to fix and scale before writing the final paper.

## 1. Priority Audit: What Is Blocking Paper-Grade Results?

| Priority | Gap / Bottleneck | Evidence From Current Runs | Concrete Fix |
|---|---|---|---|
| **P0 (Critical)** | **Generator too weak (`Qwen2.5-0.5B`)** | Even `oracle` (100% gold kept) gets only **0.08 EM** (`55/60` wrong on Run A; `11/12` wrong on Run B), so `full` barely separates from `none` on Run B. | Pass `--generator Qwen/Qwen2.5-1.5B-Instruct` (or `Qwen/Qwen2.5-3B-Instruct`, which fits comfortably on a 20–24 GB `medium` GPU in `float16` or `bfloat16`). |
| **P0 (Critical)** | **Test set too small (`n = 12` on DSMLP)** | 95% CIs span `[0.00, 0.25]` on EM and `[0.04, 0.36]` on F1; single question = 8.3% EM. | Prepare `--n-test 150` to `300` (with `prefill ≈ 0.2 s` on `medium`, 200 test questions across all 9 methods takes ~15–20 minutes). |
| **P1 (High)** | **LOO checkpoint selection & temperature** | In Stage 5, `dev Spearman` picked epoch 2 (`recall@gold 0.303`) over epoch 0 (`recall@gold 0.462`) because ~38 non-gold sentences have noisy `delta ≈ 0`; raw `max_delta` reached `21.8` (train) / `81.96` (dev), making `softmax(delta / 1.0)` nearly one-hot. | Try `--temp 3.0` (or `--loss mse`) in `05_train_loo.py`, and consider saving best checkpoint by top-k metric (e.g., `recall@gold` or NDCG@5) rather than full-list Spearman. |
| **P1 (High)** | **Size-matched SUP vs. full-data SUP** | Run A trained SUP on more data than LOO (12); Run B only trained SUP on 60. The paper needs both: `SUP-full` (free labels advantage) and `SUP-matched` (`--limit N`, apples-to-apples vs. LOO). | Prepare `--n-train 500` (or `1000`), run `03_loo_labels.py --n-train 150 --n-dev 30`, train `SUP-full` (`--limit 0`) and `SUP-matched` (`--limit 150`). |
| **P2 (Required by Plan)** | **Score-threshold ($\tau$) sweep missing** | Listed in `scripts_detailed.md` Addendum A5 and `draft-1.md` §5 (explicitly requested by instructor; parallels KVzap). | Add a threshold selection mode (`keep = [k for k in spans if score[k] >= tau]`) in `07_main_sweep.py` and sweep 4–5 $\tau$ cutoffs to plot accuracy vs. average cache kept. |
| **P2 (Required by Plan)** | **Multi-seed variance (3 scorer seeds, 5 random seeds)** | Currently single `seed=0` only. | Loop `--seed 0 1 2` in `04_train_sup.py` and `05_train_loo.py`, and aggregate `mean ± sd` in `09_analyze.py`. |
| **P3 (Nice to Have)** | **Answer NLL & bridge-vs-comparison split** | `07_main_sweep.py` records `type` (`bridge`/`comparison`) already, so splitting the 2×2 error table by question type in `09_analyze.py` is a ~5-line addition. | Add per-type 2×2 breakdown and export 10–20 qualitative error cases in `09_analyze.py`; optionally log gold-answer NLL during Stage 7. |

## 2. Recommended Next Run on DSMLP (`medium`, `sp26-cuda128`)

First, archive the 60/12/12 run so nothing is overwritten:

```bash
mkdir -p run_backups/run_60_12_12_qwen05b
cp -r data/processed data/loo_labels checkpoints results logs run_backups/run_60_12_12_qwen05b/
```

### Step 1: Verify `Qwen2.5-1.5B-Instruct` ceiling vs. floor on 20 dev examples (2 minutes)

Before committing to a long Stage 3 LOO run, confirm `1.5B` gives a strong gap between `full` and `none`:

```bash
export USE_TF=0
export LINGUPINGU_DTYPE=float16
export GEN="Qwen/Qwen2.5-1.5B-Instruct"

python -u scripts/01_prepare_data.py --n-train 500 --n-dev 60 --n-test 150 --seed 0 --generator "$GEN"
python -u scripts/02_full_cache_run.py --split dev --n 20 --max-new 32 --generator "$GEN" 2>&1 | tee logs/02_full_15b_dev.log
```

**Go/no-go gate:** Check that `full` EM/F1 is clearly above `none` (ideally `full` F1 > 0.45 and well above `none`). If `float16` produces NaNs or degraded answers on `1.5B`, switch `LINGUPINGU_DTYPE=bfloat16` (supported on Ampere/Hopper/Blackwell `medium` GPUs).

### Step 2: Run Stages 3–9 in a resilient workflow

Since Stages 3 and 7 are resumable, run them in order (or launch as a background batch job with `launch-sp26-cuda128.sh -b` so closing your laptop does not kill the job):

```bash
# Stage 3: LOO labels on 150 train / 30 dev (~15-25 min on medium GPU)
python -u scripts/03_loo_labels.py --n-train 150 --n-dev 30 --chunk 4 --generator "$GEN" 2>&1 | tee logs/03_loo_15b.log

# Stage 4: SUP (full 500 train) — can also run --limit 150 for size-matched comparison
for s in 0 1 2; do
  python -u scripts/04_train_sup.py --limit 0 --bs 16 --seed $s 2>&1 | tee logs/04_sup_seed${s}.log
done

# Stage 5: LOO (test --temp 3.0 to prevent one-hot softmax on large deltas)
for s in 0 1 2; do
  python -u scripts/05_train_loo.py --ex-per-step 4 --loss listnet --temp 3.0 --seed $s 2>&1 | tee logs/05_loo_seed${s}.log
done

# Stage 6: Intrinsic scorer gate (all seeds)
python -u scripts/06_check_scorers.py 2>&1 | tee logs/06_check_15b.log

# Stage 7: Main sweep on 150 test questions
python -u scripts/07_main_sweep.py --n-test 150 --max-new 32 --seed 0 --generator "$GEN" 2>&1 | tee logs/07_sweep_15b.log

# Stage 8 & 9: Profile + analysis
python -u scripts/08_profile_cost.py --n 15 --warmup 3 --max-new 32 --generator "$GEN" 2>&1 | tee logs/08_profile_15b.log
python -u scripts/09_analyze.py 2>&1 | tee logs/09_analyze_15b.log
```

## 3. Paper Writing Checklist (`draft-1.md` → Final Draft)

- [ ] Replace the three `[NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS]` markers in Section 1 using `literature-positioning-and-draft1-fillins.md`.
- [ ] Update Section 2 & 3 with the final generator (`Qwen2.5-0.5B` trial vs. `Qwen2.5-1.5B` main run), final split sizes, and the revised prompt wording.
- [ ] Add a **Results** section containing:
  - Stage 6 intrinsic ranking table (`SUP` vs. `LOO` vs. `TF-IDF` vs. `Random`)
  - Stage 7/9 accuracy-vs-budget curve + table with 95% bootstrap CIs
  - Paired bootstrap F1 table (`SUP vs. LOO`, `SUP/LOO vs. SnapKV/H2O/TF-IDF`)
  - Error 2×2 table separating selection failures from generator reasoning failures (and split by `bridge` vs. `comparison`)
  - Stage 8 latency + KV-cache memory table showing ~66% KV reduction with ~11–12 ms scorer overhead
- [ ] Add a **Limitations & Discussion** section noting: simplified one-shot head-averaged SnapKV/H2O baselines, single-sentence scoring on multi-hop bridge questions, LOO filtering of long-answer high-NLL questions, and post-prefill eviction saving decode/memory cost rather than prefill cost.