# Experimental Results Comparison & Analysis

This report compares the two end-to-end runs of the **LinguPingu** KV-cache pruning pipeline on HotpotQA (`Qwen/Qwen2.5-0.5B-Instruct` generator + `google/bert_uncased_L-4_H-256_A-4` sentence scorer):

- **Run A (Local Mac MPS trial):** Original prompt, `max_new_tokens=16`, 60 test questions, SUP trained on the full local training split, and LOO trained on **12 labeled questions** (reduced due to Apple Silicon MPS OOM).
- **Run B (DSMLP GPU run):** Revised short-answer prompt, `max_new_tokens=32`, `float32`, **60 training / 12 dev / 12 test questions**, size-matched **SUP (60 train)** vs. **LOO (55 labeled train / 11 labeled dev)**, profiled on `gpu-class=medium` (`sp26-cuda128`).

Because the two runs differ in prompt wording, `max_new_tokens`, training size, and test-set size, treat cross-run comparisons as directional diagnostics rather than controlled apples-to-apples benchmarks.

## 1. Executive Summary of Findings

1. **Scaling LOO from 12 to 55 labeled training examples produced a dramatic jump in evidence selection.** LOO's intrinsic `recall@gold` rose from **0.044** (indistinguishable from random `0.041`) to **0.454**, and its downstream gold-sentence retention rose from **11% / 36% / 52%** to **48% / 69% / 84%** across budgets `0.1 / 0.3 / 0.5`.
2. **In a size-matched regime (~55–60 training questions), LOO matched or edged out SUP on evidence retention.** On Run B, LOO kept **48% / 69% / 84%** of gold sentences vs. SUP's **35% / 70% / 76%**, and beat SUP on Stage 6 `recall@gold` (`0.454` vs. `0.354`) and `gold in top5` (`0.250` vs. `0.083`).
3. **Both learned sentence scorers beat one-shot attention baselines (SnapKV-style and H2O-style) by wide margins on evidence retention.** Across both runs, `snapkv` and `h2o` kept only **0%–25%** of complete gold sentences and retained all gold sentences on **0%–2%** of questions, whereas `sup` and `loo` (55 train) kept **35%–94%** of gold sentences.
4. **The downstream accuracy bottleneck is Qwen2.5-0.5B's multi-hop reasoning, not sentence selection.** Even `oracle` (keeping 100% of gold sentences at budgets `0.3` and `0.5`) achieved only **0.08 EM / 0.16–0.17 F1** on Run A (`55/60` kept-and-wrong) and **0.08 EM / 0.18 F1** on Run B (`11/12` kept-and-wrong).
5. **DSMLP `medium` GPU (`sp26-cuda128`) cut prefill latency by ~12× and scoring overhead to ~11–12 ms**, making larger generators (`Qwen2.5-1.5B-Instruct` or `3B`) and larger test sweeps (`n >= 100`) practical.

## 2. Run Configuration Comparison

| Setting | Run A (Local Mac MPS) | Run B (DSMLP GPU) |
|---|---|---|
| Hardware | Mac (Apple MPS; OOM at Q30 in Stage 7) | GTX 1080 Ti (Stages 1–5), `medium` GPU (Stages 7–9) |
| Software stack | Local `.venv` (Transformers 5.x) | `sp26-cuda128` (PyTorch 2.11.0+cu128, Transformers 5.8.1) |
| Generator & dtype | `Qwen2.5-0.5B-Instruct` | `Qwen2.5-0.5B-Instruct` (`float32`) |
| Prompt wording | Original (`Reply with only the short answer (a few words, or yes/no)...`) | Revised (`Return only the requested name, entity, or short phrase. Use yes or no only when...`) |
| `max_new_tokens` | 16 | 32 |
| SUP training size | Larger local split (12m18s, 3 epochs) | 60 questions (`bs=8`, 3 epochs) |
| LOO training / dev size | 12 train / 5 dev | 55 train (5 skipped) / 11 dev (1 skipped) |
| Test set size (`n`) | 60 | 12 |
| Budgets evaluated | 0.1, 0.3, 0.5 (+ 0.0 `none`, 1.0 `full`) | 0.1, 0.3, 0.5 (+ 0.0 `none`, 1.0 `full`) |

## 3. LOO Label Quality & Scorer Training Diagnostics

### Stage 3 LOO Answer Key (Run B, 60 train / 12 dev)

| Split | Retained | Skipped | Mean Δ (gold) | Mean Δ (non-gold) | Top-Δ sentence is gold |
|---|---:|---:|---:|---:|---:|
| Train | 55 / 60 | 5 | +1.446 | -0.036 | 69.1% |
| Dev | 11 / 12 | 1 | +7.151 | +0.101 | 63.6% |

Removing a gold sentence increased Qwen's negative log-likelihood of the gold answer far more than removing a non-gold sentence, confirming that the LOO signal tracks true supporting evidence once the `num_logits_to_keep` / `logits_to_keep` bug was fixed.

### Stage 4 & 5 Training Behavior

| Run | Scorer | Best Epoch Saved | Selection Metric | Peak Dev `recall@gold` | Diagnostic Note |
|---|---|---|---|---:|---|
| Run A | `sup` | Epoch 0 | Dev AUPRC `0.487` | `0.560` | Overfit after epoch 0 (`0.412` → `0.436`) |
| Run A | `loo` (12 ex) | Epoch 0 | Dev Spearman `0.062` | `0.000` | Too few examples; pipeline check only |
| Run B | `sup` (60 ex) | Epoch 0 | Dev AUPRC `0.308` | `0.347` (ep 1) | Small train/dev split; early peak |
| Run B | `loo` (55 ex) | Epoch 2 | Dev Spearman `0.030` | `0.462` (ep 0) | Spearman over ~38 noisy non-gold sentences picked epoch 2 (`0.303` recall@gold) over epoch 0 (`0.462`) |

**Key training insight:** In `05_train_loo.py`, checkpoint selection uses full-list Spearman correlation against `delta`. Because ~38 of ~41 sentences per example are distractors with `delta ≈ 0`, Spearman is dominated by random noise in the tail. Switching model selection to a top-heavy metric (NDCG or `recall@gold` / top-k Δ overlap) and softening `softmax(delta / T)` with `--temp 2.0`–`5.0` (since raw `max_delta` reached 21.8 on train and 81.96 on dev) is a high-leverage improvement.

## 4. Intrinsic Scorer Quality (Stage 6)

| Scorer | Run A `recall@gold` (n=60) | Run A `top5` | Run A AUPRC | Run B `recall@gold` (n=12) | Run B `top5` | Run B AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 0.041 | 0.007 | 0.055 | 0.069 | 0.083 | 0.065 |
| `tfidf` | 0.400 | 0.260 | 0.311 | 0.478 | 0.250 | 0.390 |
| `sup/seed0` | **0.548** | **0.487** | **0.468** | 0.354 | 0.083 | 0.294 |
| `loo/seed0` | 0.044 | 0.020 | 0.052 | **0.454** | **0.250** | 0.233 |
| `oracle` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- On **Run A**, `sup` clearly cleared the TF-IDF gate (`0.548` vs. `0.400`), while 12-example `loo` failed (`0.044`).
- On **Run B**, 55-example `loo` jumped **10×** in `recall@gold` (`0.044` → `0.454`), tying TF-IDF on `gold in top5` (`0.250`) and beating 60-example `sup` (`0.354`). Both fell just under TF-IDF's `0.478` on this 12-question test set (where 1 question = `0.083`).

## 5. Downstream Sweep Performance (Stages 7 & 9)

### Run A: Local Mac Trial (`n = 60`, original prompt, `max_new = 16`)

| Method | Budget | EM [95% CI] | F1 [95% CI] | Gold Sent Kept | All Gold Kept | KV MB |
|---|---:|---|---|---:|---:|---:|
| `none` | 0.0 | 0.00 [0.00, 0.00] | 0.04 [0.02, 0.06] | 0.00 | 0.00 | 2.0 |
| `random` | 0.1 / 0.3 / 0.5 | 0.07 / 0.08 / 0.07 | 0.12 / 0.13 / 0.13 | 0.10 / 0.24 / 0.44 | 0.00 / 0.03 / 0.15 | 5.7 / 13.6 / 21.3 |
| `tfidf` | 0.1 / 0.3 / 0.5 | 0.08 / 0.10 / 0.10 | 0.15 / 0.17 / 0.19 | 0.46 / 0.73 / 0.82 | 0.17 / 0.47 / 0.62 | 5.7 / 13.6 / 21.4 |
| `snapkv` | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.10 | 0.14 / 0.16 / 0.17 | 0.04 / 0.15 / 0.25 | 0.00 / 0.02 / 0.02 | 5.9 / 13.7 / 21.5 |
| `h2o` | 0.1 / 0.3 / 0.5 | 0.07 / 0.08 / 0.10 | 0.12 / 0.15 / 0.19 | 0.03 / 0.12 / 0.23 | 0.00 / 0.02 / 0.02 | 5.9 / 13.7 / 21.5 |
| `sup` | 0.1 / 0.3 / 0.5 | 0.08 / 0.10 / 0.08 | 0.15 / 0.17 / 0.16 | **0.62 / 0.90 / 0.94** | **0.28 / 0.75 / 0.85** | 5.8 / 13.6 / 21.3 |
| `loo` (12 ex) | 0.1 / 0.3 / 0.5 | 0.08 / 0.10 / 0.10 | 0.14 / 0.15 / 0.18 | 0.11 / 0.36 / 0.52 | 0.00 / 0.13 / 0.23 | 5.8 / 13.5 / 21.3 |
| `oracle` | 0.1 / 0.3 / 0.5 | 0.07 / 0.08 / 0.08 | 0.15 / 0.17 / 0.16 | 0.93 / 1.00 / 1.00 | 0.78 / 1.00 / 1.00 | 5.8 / 13.5 / 21.4 |
| `full` | 1.0 | 0.12 [0.03, 0.20] | 0.21 [0.12, 0.30] | 1.00 | 1.00 | 41.1 |

### Run B: DSMLP Run (`n = 12`, revised prompt, `max_new = 32`, size-matched train)

| Method | Budget | EM [95% CI] | F1 [95% CI] | Gold Sent Kept | All Gold Kept | KV MB |
|---|---:|---|---|---:|---:|---:|
| `none` | 0.0 | 0.08 [0.00, 0.25] | 0.21 [0.06, 0.38] | 0.00 | 0.00 | 2.5 |
| `random` | 0.1 / 0.3 / 0.5 | 0.08 / 0.00 / 0.08 | 0.17 / 0.12 / 0.19 | 0.11 / 0.28 / 0.45 | 0.08 / 0.08 / 0.08 | 6.3 / 14.1 / 22.0 |
| `tfidf` | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.08 | 0.20 / 0.18 / 0.15 | 0.51 / 0.78 / 0.93 | 0.08 / 0.58 / 0.83 | 6.3 / 14.1 / 22.0 |
| `snapkv` | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.08 | 0.16 / 0.19 / 0.15 | 0.00 / 0.12 / 0.24 | 0.00 / 0.00 / 0.00 | 6.4 / 14.3 / 22.1 |
| `h2o` | 0.1 / 0.3 / 0.5 | 0.00 / 0.00 / 0.08 | 0.13 / 0.16 / 0.15 | 0.09 / 0.14 / 0.25 | 0.00 / 0.00 / 0.00 | 6.4 / 14.3 / 22.1 |
| `sup` (60 ex) | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.08 | 0.15 / 0.19 / 0.18 | 0.35 / 0.70 / 0.76 | 0.08 / 0.42 / 0.58 | 6.3 / 14.1 / 22.0 |
| `loo` (55 ex) | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.08 | 0.16 / **0.21** / 0.16 | **0.48 / 0.69 / 0.84** | **0.17 / 0.42 / 0.67** | 6.3 / 14.2 / 22.0 |
| `oracle` | 0.1 / 0.3 / 0.5 | 0.08 / 0.08 / 0.08 | 0.20 / 0.18 / 0.18 | 0.90 / 1.00 / 1.00 | 0.75 / 1.00 / 1.00 | 6.3 / 14.1 / 21.9 |
| `full` | 1.0 | 0.08 [0.00, 0.25] | 0.18 [0.04, 0.36] | 1.00 | 1.00 | 41.7 |

### Notable Statistically Separated Paired F1 Differences (95% CI excludes 0)

- **Run A (`n = 60`):**
  - `sup vs h2o` at `0.1`: **+0.035** `[+0.005, +0.072]` (SUP wins)
  - `sup vs loo` at `0.3`: **+0.014** `[+0.003, +0.028]` (SUP wins over 12-example LOO)
  - `loo vs random` at `0.5`: **+0.054** `[+0.012, +0.109]` (LOO wins)
  - `sup vs tfidf` at `0.5`: **-0.034** `[-0.073, -0.004]` (TF-IDF wins)
- **Run B (`n = 12`):**
  - `loo vs h2o` at `0.3`: **+0.055** `[+0.006, +0.108]` (LOO wins)
  - All other pairs either span `0` or sit on `0.000` boundary due to `n = 12`.

## 6. Error 2×2 Diagnosis: Selection Failure vs. Generator Failure

At budget `0.3` (a 70% context reduction):

| Method | Run A Kept & Correct | Run A Kept & Wrong | Run A Dropped & Correct | Run A Dropped & Wrong | Run B Kept & Correct | Run B Kept & Wrong | Run B Dropped & Correct | Run B Dropped & Wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 5 | **55** | 0 | 0 | 1 | **11** | 0 | 0 |
| `sup` | 5 | **40** | 1 | 14 | 1 | **4** | 0 | 7 |
| `loo` | 1 | 7 | 5 | 47 | 0 | **5** | 1 | 6 |
| `tfidf` | 2 | 26 | 4 | 28 | 1 | 6 | 0 | 5 |
| `snapkv` | 0 | 1 | 5 | **54** | 0 | 0 | 1 | **11** |
| `h2o` | 0 | 1 | 5 | **54** | 0 | 0 | 0 | **12** |

**What this proves for the paper:**
- **Attention baselines (`snapkv`, `h2o`) fail at selection:** at budget `0.3`, they dropped at least one required gold sentence on **59/60 (98%)** of Run A questions and **12/12 (100%)** of Run B questions. Any EM they got came from parametric guessing (`dropped & correct`).
- **Learned scorers (`sup`, `loo`) succeed at selection, exposing the generator ceiling:** `sup` (Run A) kept all gold evidence on **45/60 (75%)** of questions at 30% budget, yet Qwen2.5-0.5B answered **40 of those 45 wrong**—mirroring `oracle` (`55/60` wrong with 100% of gold evidence).
- **Implication:** With a stronger generator (`Qwen2.5-1.5B-Instruct` or `3B`), the large evidence-retention advantage of `sup` and `loo` over `snapkv` and `h2o` should translate directly into downstream EM/F1 gains.

## 7. Latency & Memory Profile (Stage 8, Budget 0.3)

| Method | Run A Prefill (s) | Run A Score (s) | Run A Evict (s) | Run A Decode (s) | Run A KV (MB) | Run B Prefill (s) | Run B Score (s) | Run B Evict (s) | Run B Decode (s) | Run B KV (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 2.178 | 0.0000 | 0.0097 | 0.056 | 35.27 | 0.186 | 0.0000 | 0.0016 | 0.296 | 43.17 |
| `tfidf` | 2.135 | 0.0031 | 0.0055 | 0.070 | 11.85 | 0.186 | 0.0028 | 0.0016 | 0.311 | 14.66 |
| `snapkv` | 2.317 | 0.3006 | 0.0032 | 0.049 | 11.89 | 0.187 | 0.0162 | 0.0015 | 0.292 | 14.72 |
| `sup` | 1.896 | 0.0627 | 0.0057 | 0.050 | 11.87 | 0.187 | 0.0113 | 0.0015 | 0.311 | 14.57 |
| `loo` | 2.150 | 0.0477 | 0.0042 | 0.049 | 11.60 | 0.187 | 0.0125 | 0.0015 | 0.198 | 14.57 |

- **Memory savings:** At budget `0.3`, KV cache shrinks by **~66%** (from `35.27 → ~11.8 MB` on Run A; `43.17 → ~14.6 MB` on Run B).
- **Scorer overhead is tiny:** On DSMLP `medium`, `sup` (`11.3 ms`) and `loo` (`12.5 ms`) are actually **faster than `snapkv` scoring (`16.2 ms`)** and add only ~6% to prefill time (`187 ms`), without needing eager attention weights (`output_attentions=True`).
- **Note on decode time:** Run B's decode time (`0.20–0.31 s`) is higher than Run A's (`0.05–0.07 s`) because Run B used `max_new_tokens=32` (vs. 16) and `float32`.