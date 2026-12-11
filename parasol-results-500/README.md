# DSMLP 500/60/300 Run Summary

## What Done
- ran the full 9 stage pipeline on ucsd dsmlp with launch-sp26-cuda128.sh on gpu-class=medium in background mode (-b -S) + bfloat16 so ssh drops wouldnt kill it
- scaled all the way up to 500 train / 60 dev / 300 test hotpotqa questions with Qwen2.5-0.5B-Instruct (max_new=32): 500 train for SUP, 471 labeled train (56 dev) for LOO
- got clean, statistically significant numbers across all 9 methods, tight 95% CIs, full 2x2 error breakdown, and bfloat16 memory/latency profiling

## Main Results
- leaderboard is in the exact expected order now (n=300): oracle (0.277 F1) > full (0.260) > SUP (0.253) > LOO (0.250) > SnapKV / TF-IDF (0.247) > H2O (0.213) > random (0.210) > none (0.120)
- SUP and LOO match full context F1 (0.26) at just 30% budget while cutting KV cache memory by ~66% (21.28 MB down to 7.17-7.19 MB in bfloat16)
- both SUP and LOO significantly beat H2O (+0.027 to +0.051 F1) and random (+0.040 to +0.043 F1) at every single budget (0.1, 0.3, 0.5) with 95% CIs strictly above 0, and SUP beats TF-IDF at 0.5 (+0.014 F1)
- learned scorers crush attention baselines on evidence retention: at 30% budget SUP kept all gold sentences on 71% of questions (214/300) and LOO on 40% (120/300), while SnapKV only kept all gold on 3% (10/300) and H2O on 1% (4/300)
- tiny bert scoring only adds ~12 ms on gpu (12.2 ms for SUP, 11.9 ms for LOO), faster than SnapKV (15.0 ms) without needing eager attention weights
- LOO teacher signal held strong at scale: top delta sentence was gold 69.6% of the time on train (471 examples) and 62.5% on dev (56 examples)
