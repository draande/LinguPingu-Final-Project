# Scorer Graph Explanation

## Panel A (Retention)

### 10% Context Budget
- LOO (48%) and TF-IDF (51%) already keep about half the gold sentences, with SUP at 35%
- random keeps 11%
- H2O keeps 9%
- SnapKV drops to 0%

### 30% Context Budget
- LOO (69%) and SUP (70%) keep about 5x more gold supporting sentences than H2O (14%) and SnapKV (12%)
- H2O and SnapKV do worse than random (28%)
- TF-IDF reaches 78%
- oracle hits 100%

### 50% Context Budget
- LOO at 84%
- SUP at 76%
- TF-IDF at 93%
- H2O at 25%
- SnapKV at 24%
- random at 45%

## Panel B (Downstream F1)

### Generator Bottleneck
- oracle (100% gold sentences kept at 0.3 and 0.5) caps at 0.18 F1, identical to full context (0.18) and lower than none (0.21, answering from memory alone)
- on the 12-question split, the 0.5B model cannot reliably turn retained evidence into the right multi-hop answer, masking Panel A's retention gains

### Pruned Scorers vs. Baselines
- at 30% budget:
- LOO at 0.21 F1
- SUP and SnapKV at 0.19 F1
- H2O at 0.16 F1
- random at 0.12 F1

## Panel C (LOO Scaling Jump)

### 12 vs. 55 LOO Training Examples
- scaling LOO from 12 to 55 training examples turned it from near-random into a real evidence selector
- Stage 6 recall@gold jumped about 10x (0.04 to 0.45)
- gold sentences kept at 10% budget: 11% to 48%
- gold sentences kept at 30% budget: 36% to 69%
- gold sentences kept at 50% budget: 52% to 84%

### Caveat
- gray bars are from the 60-question Mac trial and teal bars are from the 12-question DSMLP run
- need a larger shared test split to lock in exact gains

---

# Efficiency Graph Explanation

## Panel A (KV-Cache Memory at 30% Budget)

### Memory Reduction
- full context uses 43.2 MB per query
- all 30% budget methods drop to 14.6-14.7 MB
- SUP and LOO at 14.6 MB
- TF-IDF and SnapKV at 14.7 MB
- overall savings: about 66% smaller KV cache (about 3x less memory)

## Panel B (Latency Breakdown on DSMLP GPU)

### Total Query Time (Median, 8 examples)
- full at 484 ms
- SnapKV at 497 ms
- TF-IDF at 501 ms
- SUP at 511 ms
- LOO at 399 ms

### Breakdown
- prefill is almost the same for all methods (186-187 ms)
- eviction is tiny (1.5-1.6 ms)
- scoring is a small sliver (2.8-16.2 ms)
- decode (max_new=32) takes most of the time
- LOO is faster overall (399 ms) because it generated shorter answers (198 ms decode vs. 292-311 ms for the others)

## Panel C (Scoring Overhead: Mac MPS vs. DSMLP GPU)

### Hardware Speedup
- LOO: 47.7 ms to 12.5 ms
- SUP: 62.7 ms to 11.3 ms
- SnapKV: 300.6 ms to 16.2 ms
- TF-IDF: 3.1 ms to 2.8 ms

### BERT Scorers vs. SnapKV
- tiny BERT scorers (SUP 11.3 ms, LOO 12.5 ms) are faster than SnapKV (16.2 ms) on GPU
- they are 5-6x faster than SnapKV on Mac
- they do not need eager attention weights (output_attentions=True)

---

# Other Findings (Not in Graphs)

## Stage 3 LOO Teacher Signal
- removing gold sentences hurt Qwen's answer likelihood much more than non-gold sentences
- train (55 of 60 retained): mean delta +1.446 for gold vs. -0.036 for non-gold
- dev (11 of 12 retained): mean delta +7.151 for gold vs. +0.101 for non-gold
- highest-delta sentence was gold 69.1% of the time on train and 63.6% on dev

## Stage 6 Size-Matched LOO vs. SUP (12 Test Questions)
- with roughly equal training data (55 vs. 60), LOO beat SUP on recall@gold and top5
- LOO: recall@gold 0.454, top5 0.250, AUPRC 0.233
- SUP: recall@gold 0.354, top5 0.083, AUPRC 0.294
- TF-IDF: recall@gold 0.478, top5 0.250, AUPRC 0.390
- random: recall@gold 0.069, top5 0.083, AUPRC 0.065

## 2x2 Error Breakdown (30% Budget)
- SnapKV and H2O missed at least one gold sentence on 12/12 DSMLP questions (59/60 on Mac)
- oracle kept all gold sentences on 12/12 DSMLP questions, yet Qwen2.5-0.5B still got 11/12 wrong (55/60 wrong on Mac)
- shows attention baselines fail at selection, while learned scorers succeed at selection and hit the generator ceiling

## Stage 5 LOO Training Quirk
- checkpoint selection used full-list Spearman correlation across all ~41 sentences per question
- about 38 distractor sentences have near-zero delta, which adds noise
- this picked epoch 2 (0.303 dev recall@gold) instead of epoch 0 (0.462 dev recall@gold)
- easy fix for next run: switch selection metric to NDCG or recall@gold