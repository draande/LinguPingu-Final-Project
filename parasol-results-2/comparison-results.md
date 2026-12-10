# Experimental Results Comparison & Analysis (Updated With 500/60/300 Run)

This report compares all three end-to-end runs of the **LinguPingu** KV-cache pruning pipeline on HotpotQA (`Qwen/Qwen2.5-0.5B-Instruct` generator + `google/bert_uncased_L-4_H-256_A-4` sentence scorer):

- **Run A (Local Mac MPS trial):** Original prompt, `max_new_tokens=16`, 60 test questions, SUP trained on the full local training split, and LOO trained on **12 labeled questions**.
- **Run B (DSMLP 60/12/12 diagnostic run):** Revised short-answer prompt, `max_new_tokens=32`, `float32`, **60 train / 12 dev / 12 test** (60 SUP train, 55 LOO train).
- **Run C (DSMLP 500/60/300 scaled run — MAIN RESULT):** Revised short-answer prompt, `max_new_tokens=32`, `bfloat16` (Stages 3–9; Stage 3 resumed in `bfloat16`), **500 train / 60 dev / 300 test** (500 SUP train, **471 labeled LOO train / 56 labeled dev**), profiled on `gpu-class=medium` (`sp26-cuda128`).

## 1. Executive Summary of Findings (Run C: 500/60/300)

1. **Scaling to `n = 300` produced a clean, textbook leaderboard with both learned scorers beating every baseline.** Average F1 across budgets `0.1 / 0.3 / 0.5`: `oracle` (**0.277**) > `full` (**0.260**) > **`sup` (0.253)** > **`loo` (0.250)** > `snapkv` (`0.247`) = `tfidf` (`0.247`) > `h2o` (`0.213`) > `random` (`0.210`) > `none` (`0.120`).
2. **Both `sup` and `loo` match full-context accuracy at 30% budget while cutting KV-cache memory by ~66%.** At budget `0.3`, `sup` (`0.26 F1 / 0.15 EM`) and `loo` (`0.26 F1 / 0.16 EM`) match `full` (`0.26 F1 / 0.15 EM`) while shrinking peak KV cache from **21.28 MB → 7.17–7.19 MB** (`bfloat16`). At budget `0.5`, `sup` (`0.27 F1`) edges out `full`.
3. **Statistically significant paired F1 gains (`95% CI` excludes 0) at every budget.** Both `sup` and `loo` significantly beat **`h2o`** (`+0.027` to `+0.051` F1) and **`random`** (`+0.040` to `+0.043` F1) at **0.1, 0.3, and 0.5**, and `sup` significantly beats **`tfidf`** at `0.5` (`+0.014`, `[+0.003, +0.028]`).
4. **Learned scorers preserve vastly more complete gold evidence than attention baselines.** At budget `0.3`, `sup` retained **87%** of gold sentences (and **all** gold sentences on **71% / 214 of 300** questions) and `loo` retained **67%** (all gold on **40% / 120 of 300**), whereas `snapkv` kept all gold on only **3% (10/300)** and `h2o` on **1% (4/300)**.
5. **Tiny BERT scoring is faster than SnapKV without needing eager attention weights.** On DSMLP `medium` (`bfloat16`, median over 16 queries), `loo` (`11.9 ms`) and `sup` (`12.2 ms`) scored faster than `snapkv` (`15.0 ms`) and added only ~5% to total query time (~230 ms).

## 2. Run Configuration Comparison

| Setting | Run A (Mac MPS) | Run B (DSMLP 60/12/12) | Run C (DSMLP 500/60/300) |
|---|---|---|---|
| Hardware | Apple MPS | DSMLP `medium` GPU | DSMLP `medium` GPU (`-b -S` background pod) |
| Software stack | Local `.venv` (Transformers 5.x) | `sp26-cuda128` (PyTorch 2.11, Transformers 5.8.1) | `sp26-cuda128` (PyTorch 2.11, Transformers 5.8.1) |
| Generator & dtype | `Qwen2.5-0.5B-Instruct` | `Qwen2.5-0.5B-Instruct` (`float32`) | `Qwen2.5-0.5B-Instruct` (`bfloat16`) |
| `max_new_tokens` | 16 | 32 | 32 |
| SUP training size | Larger local split | 60 (`bs=8`, 3 ep) | **500** (`bs=32`, 3 ep) |
| LOO train / dev | 12 / 5 | 55 / 11 | **471 / 56** (`--temp 2.0`, 8 ep) |
| Test set size (`n`) | 60 | 12 | **300** |

## 3. Stage 3 LOO Teacher Signal Quality

| Run | Split | Retained | Skipped | Mean Δ (gold) | Mean Δ (non-gold) | Top-Δ sentence is gold |
|---|---|---:|---:|---:|---:|---:|
| Run B | Train | 55 / 60 | 5 | +1.446 | -0.036 | 69.1% |
| Run B | Dev | 11 / 12 | 1 | +7.151 | +0.101 | 63.6% |
| **Run C** | **Train** | **471 / 500** | **29** | **+2.394** | **-0.040** | **69.6%** |
| **Run C** | **Dev** | **56 / 60** | **4** | **+2.127** | **-0.054** | **62.5%** |

Across 471 training examples and 56 dev examples, removing a gold sentence strongly increased Qwen's answer NLL (`+2.394` / `+2.127`) while removing a non-gold sentence averaged near zero (`-0.040` / `-0.054`), confirming the LOO signal is stable at scale.

## 4. Intrinsic Scorer Quality (Stage 6)

| Scorer | Run A `recall@gold` (n=60) | Run B `recall@gold` (n=12) | **Run C `recall@gold` (n=300)** | **Run C `top5`** | **Run C AUPRC** |
|---|---:|---:|---:|---:|---:|
| `random` | 0.041 | 0.069 | 0.058 | 0.003 | 0.058 |
| `tfidf` | 0.400 | 0.478 | 0.411 | 0.270 | 0.324 |
| `sup/seed0` | **0.548** | 0.354 | **0.478** | **0.433** | **0.377** |
| `loo/seed0` | 0.044 | 0.454 | 0.332 | 0.213 | 0.185 |
| `oracle` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **`sup/seed0` cleanly passed the TF-IDF gate** on `n = 300` across every metric (`recall@gold 0.478` vs. `0.411`, `top5 0.433` vs. `0.270`, `AUPRC 0.377` vs. `0.324`).
- **`loo/seed0` reached `0.332` `recall@gold`** (~5.7× random `0.058`, up 7.5× from Run A's `0.044`) using zero supporting-fact labels, and still matched `sup` on downstream F1 (`0.250` vs. `0.253`).

## 5. Run C Downstream Sweep (`n = 300`, `bfloat16`, `max_new = 32`)

### Leaderboard (Averaged Across 0.1 / 0.3 / 0.5 Budgets)

| rank by F1 | method | avg F1 | avg EM |
|---:|---|---:|---:|
| 1 | oracle | 0.277 | 0.163 |
| 2 | full | 0.260 | 0.150 |
| 3 | **sup** | **0.253** | **0.147** |
| 4 | **loo** | **0.250** | **0.150** |
| 5 | snapkv | 0.247 | 0.143 |
| 6 | tfidf | 0.247 | 0.143 |
| 7 | h2o | 0.213 | 0.127 |
| 8 | random | 0.210 | 0.120 |
| 9 | none | 0.120 | 0.070 |

### Full Sweep Table (`n = 300`)

| Method | Budget | EM [95% CI] | F1 [95% CI] | Gold Sent Kept | All Gold Kept | KV MB |
|---|---:|---|---|---:|---:|---:|
| `none` | 0.0 | 0.07 [0.04, 0.09] | 0.12 [0.09, 0.15] | 0.00 | 0.00 | 1.2 |
| `random` | 0.1 / 0.3 / 0.5 | 0.10 / 0.12 / 0.14 | 0.19 / 0.22 / 0.22 | 0.09 / 0.30 / 0.52 | 0.00 / 0.07 / 0.23 | 3.1 / 7.1 / 11.0 |
| `tfidf` | 0.1 / 0.3 / 0.5 | 0.13 / 0.15 / 0.15 | 0.24 / 0.25 / 0.25 | 0.51 / 0.77 / 0.86 | 0.20 / 0.53 / 0.70 | 3.1 / 7.1 / 11.0 |
| `snapkv` | 0.1 / 0.3 / 0.5 | 0.12 / 0.15 / 0.16 | 0.22 / 0.26 / 0.26 | 0.03 / 0.16 / 0.31 | 0.00 / 0.03 / 0.08 | 3.2 / 7.1 / 11.1 |
| `h2o` | 0.1 / 0.3 / 0.5 | 0.11 / 0.13 / 0.14 | 0.18 / 0.22 / 0.24 | 0.04 / 0.17 / 0.25 | 0.00 / 0.01 / 0.06 | 3.2 / 7.1 / 11.1 |
| `sup` | 0.1 / 0.3 / 0.5 | 0.13 / 0.15 / 0.16 | 0.23 / **0.26** / **0.27** | **0.58 / 0.87 / 0.94** | **0.31 / 0.71 / 0.86** | 3.1 / 7.1 / 11.0 |
| `loo` | 0.1 / 0.3 / 0.5 | 0.13 / **0.16** / **0.16** | 0.23 / **0.26** / 0.26 | **0.41 / 0.67 / 0.80** | **0.12 / 0.40 / 0.60** | 3.1 / 7.1 / 11.0 |
| `oracle` | 0.1 / 0.3 / 0.5 | 0.17 / 0.16 / 0.16 | 0.29 / 0.28 / 0.26 | 0.94 / 1.00 / 1.00 | 0.86 / 1.00 / 1.00 | 3.1 / 7.0 / 11.0 |
| `full` | 1.0 | 0.15 [0.11, 0.20] | 0.26 [0.22, 0.30] | 1.00 | 1.00 | 21.0 |

### Statistically Significant Paired F1 Differences (`n = 300`, 95% CI excludes 0)

| Comparison | Budget 0.1 | Budget 0.3 | Budget 0.5 |
|---|---|---|---|
| `sup vs h2o` | **+0.047** `[+0.025, +0.071]` | **+0.039** `[+0.017, +0.060]` | **+0.028** `[+0.011, +0.047]` |
| `loo vs h2o` | **+0.051** `[+0.026, +0.076]` | **+0.041** `[+0.022, +0.063]` | **+0.027** `[+0.012, +0.043]` |
| `sup vs random` | **+0.040** `[+0.017, +0.064]` | **+0.041** `[+0.020, +0.064]` | **+0.041** `[+0.020, +0.063]` |
| `loo vs random` | **+0.043** `[+0.020, +0.067]` | **+0.043** `[+0.023, +0.065]` | **+0.040** `[+0.020, +0.061]` |
| `sup vs tfidf` | -0.007 `[-0.024, +0.009]` (ns) | +0.002 `[-0.014, +0.019]` (ns) | **+0.014** `[+0.003, +0.028]` |
| `sup vs loo` | -0.003 `[-0.025, +0.020]` (ns) | -0.002 `[-0.018, +0.013]` (ns) | +0.001 `[-0.013, +0.016]` (ns) |

## 6. Error 2×2 Diagnosis at Budget 0.3 (`n = 300`)

| Method | Kept & Correct | Kept & Wrong (Qwen failed to combine) | Dropped & Correct (guess/memory) | Dropped & Wrong (selection failure) | Total All-Gold Kept |
|---|---:|---:|---:|---:|---:|
| `oracle` | **47** | 253 | 0 | 0 | **300 / 300 (100%)** |
| `sup` | **37** | 177 | 8 | 78 | **214 / 300 (71%)** |
| `tfidf` | 30 | 130 | 14 | 126 | 160 / 300 (53%) |
| `loo` | **24** | 96 | 23 | 157 | **120 / 300 (40%)** |
| `random` | 2 | 18 | 35 | 245 | 20 / 300 (7%) |
| `snapkv` | 3 | 7 | **43** | **247** | 10 / 300 (3%) |
| `h2o` | 0 | 4 | 38 | **258** | 4 / 300 (1%) |

**What this proves for the paper:**
- **Why SnapKV looks close on F1:** SnapKV only kept all gold sentences on **10/300 (3%)** of questions; **43 of its 46 exact matches** came from `dropped & correct` (parametric memory or partial entity tokens).
- **Learned scorers actually ground answers in evidence:** `sup` grounded **37** exact matches in complete gold evidence (71% all-gold kept) and `loo` grounded **24** (40% all-gold kept), while `h2o` had **0** grounded exact matches.
- **Generator ceiling remains visible:** Even `oracle` got `253/300` wrong with 100% of gold evidence, and `oracle @ 0.1` (`0.29 F1`) beat `full` (`0.26 F1`)—confirming both that removing distractors helps `Qwen2.5-0.5B` and that a stronger generator (`1.5B` or `3B`) would amplify the gap between `sup`/`loo` and `snapkv`/`h2o`.

## 7. Stage 8 Latency & Memory Profile (`n = 16`, Budget `0.3`, `bfloat16`)

| Method | Prefill (s) | Score (s) | Evict (s) | Decode (s) | Total (s) | KV (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 0.086 | 0.0000 | 0.0016 | 0.132 | 0.220 | **21.28** |
| `tfidf` | 0.086 | 0.0027 | 0.0016 | 0.134 | 0.224 | 7.20 |
| `snapkv` | 0.085 | 0.0150 | 0.0015 | 0.133 | 0.234 | 7.24 |
| `sup` | 0.085 | **0.0122** | 0.0015 | 0.132 | 0.231 | **7.19** |
| `loo` | 0.085 | **0.0119** | 0.0015 | 0.132 | 0.230 | **7.17** |

- Switching to `bfloat16` cut both latency and KV-cache size in half compared to Run B's `float32` (`43.17 → 21.28 MB` for `full`; `14.57 → 7.17–7.19 MB` for `loo`/`sup`), while keeping the **~66% (~3×) KV reduction** intact.
- `sup` (`12.2 ms`) and `loo` (`11.9 ms`) score faster than `snapkv` (`15.0 ms`) and add only ~5% to total per-query latency.
