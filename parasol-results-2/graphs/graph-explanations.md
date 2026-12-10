# Scorer Graph Explanation (500/60/300 Run)

## Panel A (Gold Sentences Kept, n=300)

### 10% Context Budget
- SUP leads at 58%, followed by TF-IDF at 51% and LOO at 41%
- oracle is at 94%
- random keeps 9%
- H2O keeps 4% and SnapKV keeps 3%

### 30% Context Budget
- SUP reaches 87% and LOO reaches 67% (TF-IDF 77%, oracle 100%)
- SUP keeps over 5x more gold sentences than H2O (17%) and SnapKV (16%)
- LOO keeps about 4x more than H2O and SnapKV
- both H2O and SnapKV still do worse than random (30%)

### 50% Context Budget
- SUP at 94%
- TF-IDF at 86%
- LOO at 80%
- random at 52%
- SnapKV at 31%
- H2O at 25%

## Panel B (Downstream F1, n=300)

### Matching Full Context at 30% Budget
- full context (100% tokens) gets 0.26 F1
- both SUP (0.26) and LOO (0.26) match full context at just 30% budget while cutting KV cache memory by ~66%
- at 50% budget, SUP hits 0.27 F1 (edging out full)
- oracle at 10% budget hits 0.29 F1, showing removing distractors actually helps Qwen2.5-0.5B
- none drops to dead last at 0.12 F1 (wiping out the n=12 noise)

### Statistically Significant Wins (95% CI above 0)
- SUP and LOO significantly beat H2O (+0.027 to +0.051 F1) at every budget (0.1, 0.3, 0.5)
- SUP and LOO significantly beat random (+0.040 to +0.043 F1) at every budget
- SUP significantly beats TF-IDF at 0.5 (+0.014 F1)

## Panel C (Questions Keeping ALL Gold at 30% Budget, n=300)

### Complete Evidence Retained
- oracle: 100% (300/300)
- SUP: 71% (214/300)
- TF-IDF: 53% (160/300)
- LOO: 40% (120/300)
- random: 7% (20/300)
- SnapKV: 3% (10/300)
- H2O: 1% (4/300)

### Why This Matters
- SnapKV looks close to SUP/LOO on F1 (0.26) mostly because of guessing from memory or partial entity tokens (43 of its 46 exact matches were dropped and correct)
- SUP and LOO actually keep the supporting sentences needed to answer the question

---

# Efficiency Graph Explanation (500/60/300 Run, bfloat16)

## Panel A (KV-Cache Memory at 30% Budget)

### Memory Reduction
- full context uses 21.28 MB per query in bfloat16
- all 30% budget methods drop to about 7.2 MB
- LOO at 7.17 MB
- SUP at 7.19 MB
- TF-IDF at 7.20 MB
- SnapKV at 7.24 MB
- overall savings: about 66% smaller KV cache (about 3x less memory)

## Panel B (Median Latency Breakdown on DSMLP GPU, n=16)

### Total Query Time
- full at 220 ms
- TF-IDF at 224 ms
- LOO at 230 ms
- SUP at 231 ms
- SnapKV at 234 ms

### Breakdown
- prefill is almost identical across all methods (85-86 ms)
- decode (max_new=32) is almost identical across all methods (132-134 ms)
- eviction is tiny (1.5-1.6 ms)
- tiny BERT scoring adds only 11.9 ms (LOO) to 12.2 ms (SUP), which is faster than SnapKV (15.0 ms) and adds only ~5% to total time without needing eager attention weights

---

# Other Findings (Not in Graphs)

## 500/60/300 Leaderboard (avg F1 / avg EM across 0.1, 0.3, 0.5)
- 1. oracle: 0.277 F1 / 0.163 EM
- 2. full: 0.260 F1 / 0.150 EM
- 3. SUP: 0.253 F1 / 0.147 EM
- 4. LOO: 0.250 F1 / 0.150 EM
- 5. SnapKV: 0.247 F1 / 0.143 EM
- 6. TF-IDF: 0.247 F1 / 0.143 EM
- 7. H2O: 0.213 F1 / 0.127 EM
- 8. random: 0.210 F1 / 0.120 EM
- 9. none: 0.120 F1 / 0.070 EM

## Stage 3 LOO Teacher Signal (500 Train / 60 Dev)
- train (471 of 500 retained): mean delta +2.394 for gold vs. -0.040 for non-gold
- dev (56 of 60 retained): mean delta +2.127 for gold vs. -0.054 for non-gold
- highest-delta sentence was gold 69.6% of the time on train and 62.5% on dev

## Stage 6 Intrinsic Scorer Quality (300 Test Questions)
- SUP cleared the TF-IDF gate on every metric: recall@gold 0.478 (vs TF-IDF 0.411), top5 0.433 (vs 0.270), AUPRC 0.377 (vs 0.324)
- LOO hit recall@gold 0.332 (about 5.7x random at 0.058), top5 0.213, AUPRC 0.185, and still tied SUP on downstream F1 with zero human supporting-fact labels

## 2x2 Error Breakdown at 30% Budget (300 Test Questions)
- oracle: 47 kept and correct, 253 kept and wrong, 0 dropped
- SUP: 37 kept and correct, 177 kept and wrong, 8 dropped and correct, 78 dropped and wrong
- LOO: 24 kept and correct, 96 kept and wrong, 23 dropped and correct, 157 dropped and wrong
- SnapKV: 3 kept and correct, 7 kept and wrong, 43 dropped and correct, 247 dropped and wrong
- H2O: 0 kept and correct, 4 kept and wrong, 38 dropped and correct, 258 dropped and wrong
