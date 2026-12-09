# Scripts in detail: inputs, outputs, internal workflow, handoffs

**Note:** the scripts have since been built. Sections 0 to 8 below describe the original design (numbered 00 to 08). See **Addendum A** at the end for how the built scripts (numbered 01 to 09 to match Figure 1) compare.

Per-script reference for the mock-up in [`script_workflow.md`](script_workflow.md). Pseudocode for the algorithms is in [`encoder_pseudocode.md`](encoder_pseudocode.md). All schemas below are **proposed**; agree on them on day 0 (they are the contracts between teammates).

## 0. The shared contracts (the "wiring")

Four artifacts are passed between scripts. If these are fixed, the scripts can be written in parallel.

| Artifact | Format | Produced by | Consumed by |
|---|---|---|---|
| **Processed examples** `data/processed/{split}.jsonl` | one JSON per example (schema A) | 00 | 01, 02, 03, 04, 05, 06, 07 |
| **Split ids** `data/splits/{train,dev,test}.json` | list of example ids | 00 | all |
| **LOO labels** `data/loo_labels/*.parquet` | one row per (ex_id, sentence_idx) (schema B) | 02 | 04 |
| **Scorer checkpoints** `checkpoints/{sup,loo}/seed{n}.pt` + `meta.json` | torch state dict + config | 03, 04 | 05, 06, 07 |
| **Sweep log** `results/main_sweep.parquet` | one row per (method, budget, ex_id) (schema C) | 06 | 08 |

**Schema A, processed example**
```json
{ "id": "5a8b57f2...", "type": "bridge", "question": "...", "answer": "Hale University",
  "sentences": [ {"k": 0, "title": "Moon Garden", "para": 0, "sent": 0, "text": "Ada wrote ...", "is_gold": true}, ... ],
  "n_sentences": 41 }
```
(Qwen token spans are *not* stored here: they depend on the generator's tokenizer, so they're computed by `data.prompt.build()` and cached in `data/processed/prompts_{generator}.pkl`.)

**Schema B, LOO label row:** `ex_id, k, delta, base_nll, n_sent`
**Schema C, sweep row:** `method, budget, ex_id, keep_tokens(list), kept_sent(list), answer, em, f1, ans_nll, t_prefill, t_score, t_evict, t_decode, kv_bytes, peak_mem`

---

## 00 · `00_prepare_data.py` — build the dataset once

**Purpose:** turn raw HotpotQA into fixed, reproducible splits and clean per-sentence records. Every later number depends on these ids being identical.

**Inputs:** HF `hotpotqa/hotpot_qa` (`distractor`), `configs/data.yaml` (seed, split sizes).

**Workflow**
1. Download/load train (90,447) and validation (7,405).
2. Flatten each example into sentence records; label `is_gold` from `supporting_facts` by matching `(title, sent_id)`.
3. Drop or flag malformed examples (missing paragraph, gold index out of range).
4. Split: `dev` = 1,500 held out from train; `train` = rest; `test` = 1,000 fixed ids sampled from validation.
5. Sample `train_loo` = the 2–4k subset used for LOO (also saved, so SUP can be run at matched size).
6. Print statistics: sentences per example (mean/min/max), tokens per prompt, bridge/comparison counts.

**Outputs:** `data/processed/{train,dev,test}.jsonl`, `data/splits/*.json`, `results/data_stats.json`.

**Feeds into:** every other script. Item 6 sets compute estimates for 02 and 06 (real N per example, real prompt lengths).

**Done when:** a test asserts each token (later, in 01) maps to exactly one segment; split files are committed.

---

## 01 · `01_run_full_cache.py` — baseline sanity and prompt tuning

**Purpose:** confirm the frozen Qwen can answer HotpotQA with the *full* context, fix the prompt, and get the first timing numbers.

**Inputs:** `data/processed/dev.jsonl`, `configs/generator.yaml` (model id + pinned revision, dtype, `max_new_tokens=32`, greedy).

**Workflow**
1. Load Qwen (frozen, `eval()`, `no_grad`).
2. For each dev example: build prompt (`data.prompt.build`), prefill, greedy decode.
3. Extract and normalise the answer; compute EM / F1 with the HotpotQA normaliser.
4. Repeat with context removed (budget 0 = **no-context**) to measure parametric memory.
5. Try 2–3 prompt wordings; pick the best on dev. Freeze as `prompt_v1.txt`.
6. Time 20 examples (prefill vs decode) to estimate the cost of 06.

**Outputs:** `prompt_v1.txt`, `results/dev_full.json` (EM/F1 for full and no-context), `results/timing_estimate.json`, cached `prompts_{generator}.pkl` (token spans).

**Feeds into:** 02 and 06 use `prompt_v1.txt` (LOO labels must be computed with the same prompt Qwen sees at test time). 06 uses the timing estimate to choose `n_test`.

**Gate:** if full-cache EM/F1 is near zero, fix the prompt/answer extraction before anything else.

---

## 02 · `02_make_loo_labels.py` — leave-one-out importance labels

**Purpose:** create the "answer-likelihood" supervision: how much does removing each sentence hurt Qwen's probability of the gold answer?

**Inputs:** `data/processed/{train_loo,dev}.jsonl`, `prompt_v1.txt`, Qwen config.

**Workflow** (per example)
1. Build the full prompt; compute `base = NLL(answer | full)` by teacher forcing the gold answer tokens.
2. For each sentence k in 0..N−1: rebuild the prompt without sentence k; compute `NLL(answer | prompt \ k)`; `delta[k] = that − base`. Batch the N ablated prompts.
3. Filter: skip the example if `base` is very high (Qwen can't produce the answer at all) or `std(delta)` is ~0 (no signal). Log the skip rate.
4. Append rows to parquet; checkpoint every ~100 examples so a crash resumes.
5. Optional `--variant looevict`: instead of removing text, prefill once and delete sentence k's cache entries (needs the evict module).

**Outputs:** `data/loo_labels/{train,dev}.parquet` (schema B), `results/loo_label_stats.json` (skip rate, Δ distribution, correlation of Δ with `is_gold`).

**Feeds into:** 04 only. The Δ-vs-gold statistics are an early, useful result: how often are gold sentences also high-Δ?

**Cost:** ≈ (N+1) × n_examples Qwen passes. This is the slowest step before 06; run it in the background right after 01. Cut `--n-train`, not corners.

---

## 03 · `03_train_sup.py` — scorer with supporting-fact supervision

**Purpose:** train the encoder to rank sentences using human gold labels.

**Inputs:** `data/processed/train.jsonl` (+ matched `train_loo` subset for a size-controlled run), `configs/scorer_sf.yaml` (base encoder, lr, epochs, batch, `pos_weight`).

**Workflow**
1. Expand each example into N `(question, title: sentence, is_gold)` pairs.
2. Build `SentenceScorer` (encoder + linear head).
3. Loop: forward a batch, `BCEWithLogits(z, is_gold, pos_weight)`, backprop with gradient accumulation to the target batch size, step.
4. After each epoch evaluate on dev: AUPRC and Recall@(number of gold sentences) per example.
5. Keep the best checkpoint; stop early if no improvement for `patience` epochs.
6. Repeat for seeds 0, 1, 2 (and for each hyperparameter in the small grid first).

**Outputs:** `checkpoints/sup/seed{n}.pt`, `meta.json` (config, seed, dev metrics), `runs/sup/*.json` (loss curve).

**Feeds into:** 05 (intrinsic eval) and 06/07 (as policy "A-SUP"). Independent of 02, so it runs in parallel with it.

---

## 04 · `04_train_loo.py` — scorer with LOO supervision

**Purpose:** train the *same* architecture on Qwen-derived importance, so the only difference from 03 is the supervision.

**Inputs:** `data/loo_labels/{train,dev}.parquet`, `data/processed/*.jsonl`, `configs/scorer_al.yaml` (`loss ∈ {listnet, mse, pairwise}`, `T`, margin).

**Workflow**
1. Group data **by example** (all N sentences of an example in one batch row, because ranking losses compare sentences).
2. Forward all pairs, reshape scores to `[B, N]`.
3. Loss: ListNet `CE(softmax(Δ/T), softmax(z))` by default; MSE on per-example z-scored Δ, or pairwise `−log σ(z_i − z_j)` for pairs with `Δ_i − Δ_j > margin`.
4. Dev metric: NDCG against Δ and Recall@(gold count). Keep the best checkpoint; early-stop.
5. Run the small loss × lr grid on dev, then the chosen config for 3 seeds.

**Outputs:** `checkpoints/loo/seed{n}.pt`, `meta.json`, `runs/loo/*.json`.

**Feeds into:** 05, 06, 07 (policy "B-LOO").

**Dependency:** waits for 02. This is the critical path through the project.

---

## 05 · `05_eval_scorers.py` — is the scorer any good before involving Qwen?

**Purpose:** cheap intrinsic test (no generation) to catch a broken scorer before the expensive sweep.

**Inputs:** all checkpoints, `data/processed/{dev,test}.jsonl`.

**Workflow**
1. Score every sentence of every example with each checkpoint (and with TF-IDF and random for reference).
2. Compute per scorer: AUPRC vs `is_gold`; Recall@k where k = number of gold sentences; "both gold hops in top-k"; for LOO, rank correlation with Δ on dev.
3. Aggregate over seeds (mean ± sd).

**Outputs:** `results/scorer_intrinsic.csv`, plus cached score arrays `results/scores/{method}_{split}.npy` so 06 doesn't re-run the encoder if you want to reuse them.

**Feeds into:** the Results table for E1; a go/no-go gate for 06 (both must beat random and TF-IDF).

---

## 06 · `06_run_sweep.py` — the main experiment

**Purpose:** run every method at every budget on the identical test ids; this produces the numbers for the paper.

**Inputs:** `data/processed/test.jsonl`, checkpoints, `prompt_v1.txt`, `configs/eval.yaml` (methods, budgets, τ grid, `n_test`).

**Workflow** (per method × budget × example; resumable by skipping rows already present)
1. Build prompt, prefill Qwen → KV cache (timed).
2. `policy.keep_set(...)`:
   - sentence policies (SUP, LOO, TF-IDF, random, oracle): score sentences, then `select()` under the token budget;
   - token policies (SnapKV, H2O): read the prefill attention and choose tokens.
3. Evict the keep set from every layer/head (timed).
4. Greedy decode with original position ids (timed).
5. Compute EM/F1, answer NLL, gold-sentence recall, `all_gold_kept`; record KV bytes and peak memory.
6. Append one row (schema C).

Also runs the τ-threshold variant for the two scorers (professor's suggestion) and the 5 random seeds.

**Outputs:** `results/main_sweep.parquet`.

**Feeds into:** 08 (all figures/tables). 07 reuses its configuration.

**Gate:** Full at 100% must reproduce 01's full-cache numbers exactly (same ids, same prompt). If not, there is a harness bug.

---

## 07 · `07_profile.py` — cost measurement, separately and carefully

**Purpose:** latency and memory measured cleanly. Mixing these into 06's loop adds noise (GPU contention, caching).

**Inputs:** checkpoints, a fixed subset of test ids (e.g. 100), `configs/eval.yaml`.

**Workflow**
1. Warm up the GPU (discard the first runs).
2. For each method × budget: run with `torch.cuda.synchronize()` around each stage; record prefill, scoring, evict, decode times; record KV bytes (`2·L·H_kv·d·tokens·dtype`) and `max_memory_allocated`.
3. Note the attention implementation per method (SnapKV/H2O may need eager attention, which is slower and uses more memory, so flag it).
4. Repeat 3×; report median and spread.

**Outputs:** `results/profile.csv`.

**Feeds into:** 08's cost Pareto figure and the break-even analysis (does decode savings pay for scorer overhead?).

---

## 08 · `08_analyze.py` — turn logs into the paper's results

**Purpose:** all statistics and figures in one reproducible script, no manual spreadsheet steps.

**Inputs:** `results/main_sweep.parquet`, `results/profile.csv`, `results/scorer_intrinsic.csv`, gold labels.

**Workflow**
1. Per method × budget: mean EM/F1/NLL with 95% bootstrap CIs over examples.
2. Seed variation: mean ± sd across the 3 scorer seeds (SUP and LOO) and 5 random-baseline seeds.
3. Paired bootstrap: SUP vs LOO; each scorer vs SnapKV and H2O (same examples).
4. Error 2×2 per method: `(all gold kept?) × (EM correct?)`, split by bridge vs comparison; export 20 example cases for qualitative discussion.
5. Figures: accuracy vs budget (Fig 1), accuracy vs τ (Fig 2), cost Pareto (Fig 3); tables for E1 and E3–E5.
6. Check numbers quoted in the paper text against saved results.

**Outputs:** `results/figures/*.pdf`, `results/tables/*.csv|.tex`, `results/error_cases.md`.

**Feeds into:** the paper's Results and Discussion sections.

---

## How it all fits (handoffs in one view)

```
00 ─ examples + ids ─────────────────────────────────────────────┐
 │                                                                │ (all later scripts read these)
 ├─► 01 ─ prompt_v1.txt, spans cache ─┬─► 02 (same prompt for labels)
 │                                    └─► 06 (same prompt at test)
 ├─► 02 ─ Δ labels ──► 04 ─ LOO checkpoints ─┐
 ├─► 03 ─ SUP checkpoints ───────────────────┤
 │                                           ├─► 05 ─ intrinsic table / go-no-go
 │                                           └─► 06 ─ sweep log ─┬─► 08 ─ figures, tables, error cases
 │                                                               └─► 07 ─ profile ─► 08
```

**Critical path:** 00 → 01 → 02 → 04 → 05 → 06 → 08. Scripts 03 and 07 sit off it. If time runs short, shrink `--n-train` in 02 and `--n-test` in 06; do not skip 05 or the oracle and no-context runs.

**Who unblocks whom:** Faizan (00) unblocks everyone; Dax/Harvir (01) unblocks Pooja (02); Pooja (02→04) unblocks Harvir's final sweep (06) for the LOO row only, so Harvir can run all baselines and SUP while LOO labels are still being generated.

---

# Addendum A: as built vs as planned

Status when this was written: the nine scripts, `common.py`, `run_pipeline.py` and `tests/test_pipeline.py` exist in `scripts/`, `tests/` and the repo root. **Only the tests have been run** (4 of 5 pass; the failing one is a weak test, not the pruning code). Nothing below describes measured results.

## A1. Structure

| | Planned (sections above, PROJECT_PLAN §7) | Built |
|---|---|---|
| Layout | `src/linguping/` with subfolders (`data/`, `scorers/`, `cache/`, `baselines/`, `eval/`, `utils/`) plus `scripts/` | Flat: nine stage scripts plus one shared `scripts/common.py` |
| Shared code | Many small modules | One file (about 370 lines): prompt builder, cache prune/decode/select, metrics, baselines, scorer class, file helpers |
| Configuration | `configs/*.yaml` per script | Command-line flags with defaults, no YAML |
| Execution | A copy-paste block of commands | `run_pipeline.py`: `--size trial\|full`, `--from N`, `--only N`, `--generator`; runs each stage as its own process |
| Tests | `test_evict.py`, `test_segment.py`, `test_metrics.py` | One file, `tests/test_pipeline.py`, covering the same three areas |
| Numbering | 00 to 08 | **01 to 09, matching the circles in Figure 1** |

## A2. Script by script

| Figure step | Planned script | Built script | Same | Different |
|---|---|---|---|---|
| 1 | `00_prepare_data` | `01_prepare_data.py` | Streams HotpotQA distractor; test = HF validation; dev held out from train; per-sentence records with `is_gold`; prints sentence and prompt-length statistics | No `data/splits/*.json` id lists (the split files themselves are the record); span map is recomputed each time, not cached to a pickle; trial default sizes 300 / 60 / 30 |
| 2 | `01_run_full_cache` | `02_full_cache_run.py` | Full-cache and no-context runs on dev; EM / F1; prefill vs decode timing; warns if EM is near zero | No loop that tries 2 to 3 prompt wordings and writes `prompt_v1.txt`: the prompt is a single constant in `common.py`; timing is saved in `dev_full.json` instead of a separate `timing_estimate.json` |
| 3 | `02_make_loo_labels` | `03_loo_labels.py` | Δ = NLL(without) − NLL(full) with frozen Qwen; filter on very high base NLL or flat Δ; resumable; Δ-vs-gold statistics | No `looevict` variant (text removal only); JSON lines, one per example with the whole Δ list, not a parquet with one row per sentence |
| 4 | `03_train_sup` | `04_train_sup.py` | Same encoder, BCE with positive weight, dev early stopping, best checkpoint | No hyperparameter grid; one seed per invocation (the 3-seed loop is not scripted); `--limit` added for a size-matched run |
| 5 | `04_train_loo` | `05_train_loo.py` | Same encoder; examples grouped so each loss sees all of one question's sentences; ListNet default | Pairwise loss not built (ListNet and MSE only); dev metric is Spearman vs Δ, not NDCG |
| 6 | `05_eval_scorers` | `06_check_scorers.py` | AUPRC, recall of gold in top-k, all-gold-in-top-5; random and TF-IDF references; acts as the go/no-go gate | Adds an oracle reference row; output is JSON, not CSV; score arrays are not cached to `.npy`; the gate prints a verdict and only fails with `--strict` |
| 7 | `06_run_sweep` | `07_main_sweep.py` | Same nine methods; one prefill per question shared across methods; resumable; one row per (question, method, budget) | No score-threshold (τ) sweep; one seed for random and for scorer checkpoints; rows do not store the keep list or answer NLL; no peak memory field |
| 8 | `07_profile` | `08_profile_cost.py` | Separate script; GPU synchronised, warm-up discarded, median reported | Methods profiled: full, TF-IDF, SnapKV and the scorers (no H2O); no 3 repeats or spread; no peak memory (Apple GPUs expose none) |
| 9 | `08_analyze` | `09_analyze.py` | Bootstrap CIs; paired bootstrap (SUP vs LOO, scorers vs SnapKV / H2O / TF-IDF / random); error 2×2; accuracy-vs-budget figure | No mean ± sd across scorer seeds; 2×2 not split by bridge vs comparison; no τ figure, no cost Pareto figure, no export of example error cases |

## A3. What is the same (the part that matters most)

- **Flow and dependencies are unchanged:** prepare, full run, then LOO labels, then the two trainings, then the scorer gate, then the sweep, then profile and analysis. Stage 4 still runs in parallel with stage 3.
- **The nine methods are the same:** full, none, random, oracle, TF-IDF, SnapKV, H2O, SUP, LOO.
- **Core design decisions are kept:** score once after prefill; prune the cache and decode with original position ids; same encoder for both scorers so only the answer key differs; budget counted in Qwen tokens with instruction and question always kept; identical test questions for every method.
- **Contract fields:** the processed-example fields (`id, type, question, answer, sentences[k, title, para, sent, text, is_gold]`) match schema A above.
- **Resumability:** stages 3 and 7 skip rows already written.

## A4. Differences in method (not only in packaging)

1. **No-context is a real re-read.** Planned as "keep only the instruction and question" after prefill. That would still leak context, because those kept tokens were computed while the model could see everything. The built version prefills a prompt that never contains the context.
2. **SnapKV and H2O are our own simplified one-shot versions,** not an external library. Both average attention over layers and heads, so every layer and head keeps the same positions, which matches how the scorers are pruned. Original SnapKV selects per head and original H2O prunes during decoding. Results should be described as "SnapKV-style" and "H2O-style".
3. **Defaults are trial-scale:** Qwen2.5-0.5B (planned 1.5B), a tiny 11M-parameter encoder (planned MiniLM / DeBERTa-small), 16 new tokens (planned 32), budgets 0.1 / 0.3 / 0.5 (planned 0.1 to 0.5 plus the ends). `--generator` and the encoder flag change these.
4. **Prompt form:** chat template, each sentence on its own line as `[title] text`; the scorer sees `title: text`.

## A5. Gaps to close before the real run

| Gap | Why it matters |
|---|---|
| Score-threshold (τ) sweep missing | The instructor asked for it explicitly; the plan promises accuracy-vs-threshold plots |
| 3 scorer seeds and 5 random seeds not scripted | Needed for the variance analysis the proposal committed to |
| SUP vs LOO is not size-matched in the pipeline | SUP trains on all examples, LOO on a small labelled subset; run `04_train_sup.py --limit N` too |
| No automatic check that full cache at budget 1.0 equals stage 2 | Planned gate for catching harness bugs |
| Answer NLL not recorded in the sweep | Planned as a lower-variance metric |
| Pairwise LOO loss, `looevict`, and prompt-wording search not built | Optional, listed in the original plan |
| Fifth test failing | Needs a more position-sensitive tiny model; then confirm 5 of 5 pass |

## A6. Risks that only a run will reveal

- Qwen in half precision with eager attention on the Apple GPU may give NaN or garbage; if stage 2 shows that, switch to float32.
- LOO training on about 40 labelled examples is a code check, not a result: its dev Spearman is noisy.
- Raw Δ values can reach about 10, so `softmax(Δ)` is close to one-hot; the `--temp` flag softens it.
- With SnapKV or H2O in the method list, stage 7's prefill time includes attention output for every row. Use stage 8 for time comparisons.
