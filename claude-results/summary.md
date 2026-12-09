# Sweep summary (trial-scale numbers; see caveats)

## Overview

**Where the numbers come from.** Every table and the plot below are built by stage 9 (`09_analyze.py`) from
`results/main_sweep.jsonl`, which stage 7 (`07_main_sweep.py`) writes. In stage 7, Qwen reads each test question's
full prompt once, then each method decides which sentences stay in the KV cache, the rest are evicted, and Qwen
decodes an answer. Each row of the log is one (question, method, budget). Timings from stage 8
(`08_profile_cost.py`) are in `results/profile.json`, not in this file. Scorer-quality checks from stage 6 are in
`results/scorer_intrinsic.json`.

**The methods (the `method` column).** All of them use the same frozen Qwen and the same questions.
- `none`: no context at all (the question alone). The floor.
- `full`: the whole context stays in the cache (budget 1.0). The ceiling for this model.
- `random`: random sentences up to the budget.
- `tfidf`: sentences with the most word overlap with the question (a cheap lexical baseline, not retrieval).
- `snapkv`: SnapKV-style. Keeps the tokens the question's last tokens attend to most (one pass, averaged over heads).
- `h2o`: H2O-style. Half the budget for the most-attended tokens, half for the most recent.
- `sup`: our BERT-style scorer trained on HotpotQA's supporting-fact labels.
- `loo`: our BERT-style scorer trained to match leave-one-out answer effects (only 12 labelled training questions
  in this run, so treat it as a pipeline demonstration).
- `oracle`: the true gold sentences first. The best any selector could do at that budget.

**The columns.**
- `budget`: share of the context tokens the method may keep (0.1 = 10%). `full` is 1.0 and `none` is 0.0.
- `n`: number of test questions.
- `EM`: exact match, 1 if the answer equals the gold answer after normalizing, averaged over questions.
- `F1`: word-overlap score between answer and gold, with partial credit. `[..]` is a 95% bootstrap interval.
- `gold sentences kept`: average share of the supporting sentences that survived pruning (a selection-quality measure).
- `all gold kept`: share of questions where every supporting sentence survived.
- `context kept`: share of context tokens actually kept (should match the budget).
- `KV MB`: size of the cache Qwen decodes from, in megabytes.

**Bootstrap interval (the `[..]` brackets).** With only 60 questions, one average is a noisy estimate. We resample
the 60 per-question scores with replacement thousands of times, take the average of each resample, and keep the middle
95% of those averages. That range, the 95% confidence interval, shows how far the score could plausibly move with a
different set of questions. A wide interval means an uncertain result.

**How the comparisons work.** Because all methods answer the same questions, we compare them on the same question
rather than on separate averages. The paired table takes, for every question, F1 of method A minus F1 of method B,
and bootstraps that list of differences into a 95% interval. If the interval contains 0, the data do not show a clear
difference. With 60 questions the intervals are wide, so most gaps will not be clear. The error table splits each
method's questions into four groups by whether all gold sentences were kept and whether the answer was correct, which
separates "the selector dropped the evidence" from "Qwen had the evidence but still answered wrong".

| method | budget | n | EM [95% CI] | F1 [95% CI] | gold sentences kept | all gold kept | context kept | KV MB |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 60 | 0.00 [0.00,0.00] | 0.04 [0.02,0.06] | 0.00 | 0.00 | 0.00 | 2.0 |
| random | 0.1 | 60 | 0.07 [0.02,0.13] | 0.12 [0.06,0.20] | 0.10 | 0.00 | 0.10 | 5.7 |
| random | 0.3 | 60 | 0.08 [0.02,0.17] | 0.13 [0.06,0.21] | 0.24 | 0.03 | 0.30 | 13.6 |
| random | 0.5 | 60 | 0.07 [0.02,0.13] | 0.13 [0.07,0.21] | 0.44 | 0.15 | 0.50 | 21.3 |
| tfidf | 0.1 | 60 | 0.08 [0.02,0.17] | 0.15 [0.08,0.24] | 0.46 | 0.17 | 0.10 | 5.7 |
| tfidf | 0.3 | 60 | 0.10 [0.03,0.18] | 0.17 [0.10,0.27] | 0.73 | 0.47 | 0.30 | 13.6 |
| tfidf | 0.5 | 60 | 0.10 [0.03,0.18] | 0.19 [0.11,0.28] | 0.82 | 0.62 | 0.50 | 21.4 |
| snapkv | 0.1 | 60 | 0.08 [0.02,0.17] | 0.14 [0.07,0.23] | 0.04 | 0.00 | 0.10 | 5.9 |
| snapkv | 0.3 | 60 | 0.08 [0.02,0.17] | 0.16 [0.09,0.25] | 0.15 | 0.02 | 0.30 | 13.7 |
| snapkv | 0.5 | 60 | 0.10 [0.03,0.18] | 0.17 [0.10,0.26] | 0.25 | 0.02 | 0.50 | 21.5 |
| h2o | 0.1 | 60 | 0.07 [0.02,0.13] | 0.12 [0.05,0.19] | 0.03 | 0.00 | 0.10 | 5.9 |
| h2o | 0.3 | 60 | 0.08 [0.02,0.17] | 0.15 [0.08,0.23] | 0.12 | 0.02 | 0.30 | 13.7 |
| h2o | 0.5 | 60 | 0.10 [0.03,0.18] | 0.19 [0.11,0.28] | 0.23 | 0.02 | 0.50 | 21.5 |
| sup | 0.1 | 60 | 0.08 [0.02,0.17] | 0.15 [0.08,0.24] | 0.62 | 0.28 | 0.10 | 5.8 |
| sup | 0.3 | 60 | 0.10 [0.03,0.18] | 0.17 [0.09,0.26] | 0.90 | 0.75 | 0.30 | 13.6 |
| sup | 0.5 | 60 | 0.08 [0.02,0.17] | 0.16 [0.09,0.24] | 0.94 | 0.85 | 0.50 | 21.3 |
| loo | 0.1 | 60 | 0.08 [0.02,0.17] | 0.14 [0.07,0.22] | 0.11 | 0.00 | 0.10 | 5.8 |
| loo | 0.3 | 60 | 0.10 [0.03,0.18] | 0.15 [0.08,0.24] | 0.36 | 0.13 | 0.30 | 13.5 |
| loo | 0.5 | 60 | 0.10 [0.03,0.18] | 0.18 [0.10,0.27] | 0.52 | 0.23 | 0.49 | 21.3 |
| oracle | 0.1 | 60 | 0.07 [0.02,0.13] | 0.15 [0.08,0.22] | 0.93 | 0.78 | 0.10 | 5.8 |
| oracle | 0.3 | 60 | 0.08 [0.02,0.17] | 0.17 [0.10,0.25] | 1.00 | 1.00 | 0.30 | 13.5 |
| oracle | 0.5 | 60 | 0.08 [0.02,0.17] | 0.16 [0.09,0.25] | 1.00 | 1.00 | 0.50 | 21.4 |
| full | 1.0 | 60 | 0.12 [0.03,0.20] | 0.21 [0.12,0.30] | 1.00 | 1.00 | 1.00 | 41.1 |

## Paired differences in F1 (A minus B, same questions; interval covering 0 = not a clear difference)

| A vs B | budget | mean diff | 95% CI | n |
|---|---|---|---|---|
| sup vs loo | 0.1 | +0.015 | [-0.008, +0.040] | 60 |
| sup vs loo | 0.3 | +0.014 | [+0.003, +0.028] | 60 |
| sup vs loo | 0.5 | -0.025 | [-0.063, +0.004] | 60 |
| sup vs snapkv | 0.1 | +0.007 | [-0.041, +0.051] | 60 |
| sup vs snapkv | 0.3 | +0.004 | [-0.025, +0.040] | 60 |
| sup vs snapkv | 0.5 | -0.014 | [-0.063, +0.020] | 60 |
| loo vs snapkv | 0.1 | -0.008 | [-0.057, +0.038] | 60 |
| loo vs snapkv | 0.3 | -0.010 | [-0.038, +0.025] | 60 |
| loo vs snapkv | 0.5 | +0.011 | [-0.037, +0.056] | 60 |
| sup vs h2o | 0.1 | +0.035 | [+0.005, +0.072] | 60 |
| sup vs h2o | 0.3 | +0.017 | [-0.045, +0.080] | 60 |
| sup vs h2o | 0.5 | -0.031 | [-0.090, +0.019] | 60 |
| loo vs h2o | 0.1 | +0.020 | [-0.003, +0.054] | 60 |
| loo vs h2o | 0.3 | +0.004 | [-0.058, +0.065] | 60 |
| loo vs h2o | 0.5 | -0.005 | [-0.071, +0.052] | 60 |
| sup vs tfidf | 0.1 | -0.003 | [-0.053, +0.039] | 60 |
| sup vs tfidf | 0.3 | -0.008 | [-0.038, +0.016] | 60 |
| sup vs tfidf | 0.5 | -0.034 | [-0.073, -0.004] | 60 |
| loo vs tfidf | 0.1 | -0.017 | [-0.070, +0.030] | 60 |
| loo vs tfidf | 0.3 | -0.022 | [-0.051, +0.000] | 60 |
| loo vs tfidf | 0.5 | -0.008 | [-0.022, -0.000] | 60 |
| sup vs random | 0.1 | +0.030 | [-0.002, +0.068] | 60 |
| sup vs random | 0.3 | +0.038 | [-0.004, +0.088] | 60 |
| sup vs random | 0.5 | +0.029 | [-0.002, +0.075] | 60 |
| loo vs random | 0.1 | +0.016 | [-0.005, +0.046] | 60 |
| loo vs random | 0.3 | +0.024 | [-0.015, +0.070] | 60 |
| loo vs random | 0.5 | +0.054 | [+0.012, +0.109] | 60 |

## Error 2x2: all gold kept? x correct (EM)

| method | budget | kept & correct | kept & wrong (Qwen failed to combine) | dropped & correct (guess/memory) | dropped & wrong (selection failure) |
|---|---|---|---|---|---|
| random | 0.1 | 0 | 0 | 4 | 56 |
| random | 0.3 | 0 | 2 | 5 | 53 |
| random | 0.5 | 1 | 8 | 3 | 48 |
| tfidf | 0.1 | 0 | 10 | 5 | 45 |
| tfidf | 0.3 | 2 | 26 | 4 | 28 |
| tfidf | 0.5 | 2 | 35 | 4 | 19 |
| snapkv | 0.1 | 0 | 0 | 5 | 55 |
| snapkv | 0.3 | 0 | 1 | 5 | 54 |
| snapkv | 0.5 | 0 | 1 | 6 | 53 |
| h2o | 0.1 | 0 | 0 | 4 | 56 |
| h2o | 0.3 | 0 | 1 | 5 | 54 |
| h2o | 0.5 | 0 | 1 | 6 | 53 |
| sup | 0.1 | 2 | 15 | 3 | 40 |
| sup | 0.3 | 5 | 40 | 1 | 14 |
| sup | 0.5 | 5 | 46 | 0 | 9 |
| loo | 0.1 | 0 | 0 | 5 | 55 |
| loo | 0.3 | 1 | 7 | 5 | 47 |
| loo | 0.5 | 1 | 13 | 5 | 41 |
| oracle | 0.1 | 4 | 43 | 0 | 13 |
| oracle | 0.3 | 5 | 55 | 0 | 0 |
| oracle | 0.5 | 5 | 55 | 0 | 0 |

![accuracy vs budget](figures/accuracy_vs_budget.png)

## Ranking (average over the budgets each method was run at)

| rank by F1 | method | avg F1 | avg EM | avg gold sentences kept |
|---|---|---|---|---|
| 1 | full | 0.206 | 0.117 | 1.00 |
| 2 | tfidf | 0.173 | 0.094 | 0.67 |
| 3 | oracle | 0.161 | 0.078 | 0.98 |
| 4 | snapkv | 0.160 | 0.089 | 0.14 |
| 5 | sup | 0.158 | 0.089 | 0.82 |
| 6 | loo | 0.157 | 0.094 | 0.33 |
| 7 | h2o | 0.151 | 0.083 | 0.13 |
| 8 | random | 0.126 | 0.072 | 0.26 |
| 9 | none | 0.037 | 0.000 | 0.00 |

Ranked by selection quality (gold sentences kept): oracle > sup > tfidf > loo > random > snapkv > h2o.

Reading the ranking:
- Only the extremes are clearly separated: `full` on top and `none` at the bottom. Methods in between often sit within a few hundredths of F1, and their bootstrap intervals overlap, so treat their order as a near-tie.
- `oracle` keeps the true evidence, so it is the best any selector can do at that budget. If it does not beat the other methods in F1, the generator's ability to use the evidence is the limit, not the selection.
- The two orderings answer different questions. Gold sentences kept tests the selector itself. EM and F1 test whether better selection helps Qwen answer, which depends on how strong the generator is.
- The scorers beat the attention baselines (`h2o`, `snapkv`) clearly on selection, but not clearly on F1. Check the paired table before saying one beats another on F1. Possible reasons the attention baselines keep little gold evidence (not tested here): they do not read the question as a whole, `h2o` gives half its budget to the most recent tokens regardless of content, they work on tokens, so they can keep fragments of many sentences and finish none, and our one-pass, head-averaged versions are simpler than the published methods.
- Averages over budgets hide the budget curve. Use the plot and the per-budget table above for the detail.
- `loo` here uses only the few questions that stage 3 labelled, so it is a pipeline check, not a fair test of the LOO idea.